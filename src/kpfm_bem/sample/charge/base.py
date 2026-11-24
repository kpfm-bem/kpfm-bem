# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Universidad de Murcia
# Authors: Elisa Palacios-Lidón and Andrés M. Somoza
"""Surface charge (CHARGE_TYPE): the registry of charge types and the operations the solvers use.

A charge type is a subclass of ChargeType decorated with @register.  It provides the density at
arbitrary points (density), optionally a different sampling on the regular kernel grid
(grid_density, e.g. sub-pixel averaging of a sharp disk), the projection on the kernel grid of one
tip position (projection), the charge of every quadtree block (block_charges) and the extent of
its cells for the first-order methods (cell_extent_nm).  POINT marks a point charge, RASTER a
charge given as a raster, whose context holds its RegularGridInterpolator (ctx["interp"]: grid
(y, x) of pixel centres in nm, values in C/m^2), used by the outside-raster model and the
second-order window checks.  The functions below dispatch on charge_ctx["kind"].

CHARGE_DENSITY_REFERENCE = "surface": the density of the configuration is per unit of area of the
actual surface, and charge_context converts it once to the projected density used everywhere,
sigma_p = sigma sqrt(1 + |grad h|^2), with the gradient of the real topography (bicubic spline of
the raster; 1 outside it).  A raster charge is multiplied at its pixel centres; analytic charges
carry the factor in the context (ctx["area_factor"]) and are then sampled through the generic
paths of ChargeType.  The flat film of V_B carries the same projected charge as the rough film.

To add a charge type: a registered subclass in a module of this package, imported in __init__.py.
"""
import numpy as np

from kpfm_bem.bem import sample_mesh as pm

QE = 1.602176634e-19
_GAUSS_SUPPORT = float(np.sqrt(2.0*np.log(1e16)))     # exp(-r^2/2s^2) < 1e-16 beyond this many s
_REGISTRY = {}


class ChargeType:
    NAME = None
    DESCRIPTION = ""
    USES = ()                   # configuration keys read by the type
    POINT = False
    RASTER = False

    def validate(self, cfg):
        return []

    def context(self, cfg):
        return {"kind": self.NAME, "cfg": cfg}

    def density(self, ctx, Xg, Yg):
        """Projected charge density (C/m^2) at global points (nm)."""
        raise ValueError(f"charge_density_at does not handle CHARGE_TYPE={self.NAME!r}")

    def grid_density(self, ctx, Xg, Yg, xk, yk):
        """Density sampled on the kernel grid xk, yk (offsets, nm) at global points Xg, Yg."""
        return self.density(ctx, Xg, Yg)

    def support(self, cfg):
        """(a, R): the density is negligible (<1e-16 of its peak) outside [x0 - a - R, x0 + a + R] x
        [y0 - R, y0 + R]; None when not compact."""
        return None

    def projection(self, ctx, px_nm, py_nm, xk, yk, pixA):
        rho = np.asarray(local_projected_density(ctx, px_nm, py_nm, xk, yk), float)
        return {"sparse": False, "rho_dense": rho, "pixel_area_m2": pixA}

    def block_charges(self, ctx, blocks, origin_m):
        pts, w = pm.block_sampling(blocks, None)
        dens = charge_density_at(ctx, pts[..., 0]*1e9, pts[..., 1]*1e9)
        return np.sum(dens*w, axis=1)

    def cell_extent_nm(self, cfg):
        """Half size (nm) of the square around (CHARGE_X_NM, CHARGE_Y_NM) that holds the charge."""
        raise NotImplementedError


def register(cls):
    t = cls()
    if t.NAME in _REGISTRY:
        raise ValueError(f"charge type {t.NAME!r} registered twice")
    _REGISTRY[t.NAME] = t
    return cls


def available_charge_types():
    return tuple(sorted(_REGISTRY))


def get_charge_type(name):
    name = str(name).lower()
    if name not in _REGISTRY:
        raise ValueError(f"unknown CHARGE_TYPE {name!r}; available: {', '.join(available_charge_types())}")
    return _REGISTRY[name]


def _area_factor(cfg):
    """sqrt(1 + |grad h|^2) of the topography at the raster pixel centres: (xs, ys, J) in nm."""
    from scipy.interpolate import RectBivariateSpline
    from kpfm_bem.sample.topography import build_topography_context, topography_raster_nm
    xs, ys, H = topography_raster_nm(build_topography_context(cfg), extend=False)
    spl = RectBivariateSpline(ys, xs, H, kx=3, ky=3, s=0)
    hx = spl(ys, xs, dy=1); hy = spl(ys, xs, dx=1)       # RectBivariateSpline(ys, xs): dx -> y, dy -> x
    return xs, ys, np.sqrt(1.0+hx*hx+hy*hy)


def area_factor_at(ctx, Xg, Yg):
    """sqrt(1 + |grad h|^2) at global points (nm), bilinear between pixel centres, 1 outside the
    topography raster; None for a projected density."""
    if "area_factor" not in ctx:
        return None
    from scipy.ndimage import map_coordinates
    xs, ys, J = ctx["area_factor"]
    Xg = np.asarray(Xg, float); Yg = np.asarray(Yg, float)
    c = [((Yg-ys[0])/(ys[1]-ys[0])).ravel(), ((Xg-xs[0])/(xs[1]-xs[0])).ravel()]
    return map_coordinates(J, c, order=1, mode="constant", cval=1.0).reshape(Xg.shape)


def charge_context(cfg):
    t = get_charge_type(cfg["charge_type"])
    ctx = t.context(cfg)
    from kpfm_bem.config.options import charge_reference
    if charge_reference(cfg) == "surface":
        if t.POINT:
            raise ValueError('CHARGE_DENSITY_REFERENCE = "surface" does not apply to a point charge')
        ctx["area_factor"] = _area_factor(cfg)
        if t.RASTER:
            # the projected density at the pixel centres of the charge raster
            from scipy.interpolate import RegularGridInterpolator
            it = ctx.pop("interp"); ys, xs = it.grid
            X, Y = np.meshgrid(xs, ys)
            ctx["interp"] = RegularGridInterpolator((ys, xs), it.values*area_factor_at(ctx, X, Y),
                                                    bounds_error=False, fill_value=0.0)
            del ctx["area_factor"]
    return ctx


def charge_density_at(ctx, Xg, Yg):
    """Projected charge density (C/m^2) at arbitrary global points (nm).

    Disks are sampled as an indicator; callers integrate it with their own
    sub-sampling (the pixel blocks use 12x12 points per block)."""
    Xg = np.asarray(Xg, float); Yg = np.asarray(Yg, float)
    d = get_charge_type(ctx["kind"]).density(ctx, Xg, Yg)
    J = area_factor_at(ctx, Xg, Yg)
    return d if J is None else d*J


def charge_grid_density(ctx, Xg, Yg, xk, yk):
    """Projected density sampled as on a regular grid of step xk, yk (see ChargeType.grid_density)."""
    d = np.asarray(get_charge_type(ctx["kind"]).grid_density(ctx, Xg, Yg, xk, yk), float)
    J = area_factor_at(ctx, Xg, Yg)
    return d if J is None else d*J


def local_projected_density(ctx, px_nm, py_nm, xk_nm, yk_nm):
    Xo, Yo = np.meshgrid(np.asarray(xk_nm,float), np.asarray(yk_nm,float))
    Xg = float(px_nm) + Xo
    Yg = float(py_nm) + Yo
    return charge_grid_density(ctx, Xg, Yg, xk_nm, yk_nm)


def build_charge_projection(charge_ctx, px_nm, py_nm, xk_nm, yk_nm):
    """Build the projected charge ONCE for one tip position.

    The result is either sparse (point/disk) or dense (gaussian/dipole/file).
    In both cases it represents exactly the same regular kernel-grid charge
    as rasterizing it.  No physical or numerical discretization is changed.
    """
    xk=np.asarray(xk_nm,float); yk=np.asarray(yk_nm,float)
    dx=float(xk[1]-xk[0]); dy=float(yk[1]-yk[0])
    pixA=(dx*1e-9)*(dy*1e-9)
    t = get_charge_type(charge_ctx["kind"])
    if "area_factor" in charge_ctx:
        return ChargeType.projection(t, charge_ctx, px_nm, py_nm, xk, yk, pixA)
    return t.projection(charge_ctx, px_nm, py_nm, xk, yk, pixA)


def pixel_charge_projection(charge_ctx, px_nm, py_nm, xk_nm, yk_nm):
    """build_charge_projection restricted to the support of analytic charges.

    Compact analytic densities (Gaussian, dipole) are evaluated only on the kernel-grid box
    where they exceed 1e-16 of their peak and returned as a sparse projection;
    the omitted terms are below 1e-16 relative.  Other charge types are
    unchanged."""
    cfg = charge_ctx["cfg"]
    sup = get_charge_type(charge_ctx["kind"]).support(cfg)
    if sup is None:
        return build_charge_projection(charge_ctx, px_nm, py_nm, xk_nm, yk_nm)
    a, R = sup
    xk = np.asarray(xk_nm, float); yk = np.asarray(yk_nm, float)
    pixA = (float(xk[1]-xk[0])*1e-9)*(float(yk[1]-yk[0])*1e-9)
    cx = float(cfg["charge_x_nm"])-float(px_nm); cy = float(cfg["charge_y_nm"])-float(py_nm)
    ii = np.flatnonzero((xk >= cx-a-R) & (xk <= cx+a+R))
    jj = np.flatnonzero((yk >= cy-R) & (yk <= cy+R))
    if len(ii) == 0 or len(jj) == 0:
        return {"sparse": True, "idx": np.empty(0, np.int64), "rho": np.empty(0, float), "pixel_area_m2": pixA}
    X, Y = np.meshgrid(float(px_nm)+xk[ii], float(py_nm)+yk[jj])
    rho = charge_density_at(charge_ctx, X, Y)
    I, J = np.meshgrid(ii, jj)
    keep = rho != 0.0
    return {"sparse": True, "idx": (J*len(xk)+I)[keep].astype(np.int64), "rho": rho[keep],
            "pixel_area_m2": pixA}


def apply_grid_kernel_projection(kernel_pixel, projection):
    """Apply a regular-grid kernel to a precomputed charge projection."""
    K=np.asarray(kernel_pixel,float)
    if projection["sparse"]:
        idx=projection["idx"]
        if len(idx)==0:
            return 0.0
        return float(np.dot(K.ravel()[idx],projection["rho"]))
    return float(np.sum(K*projection["rho_dense"]))


def _block_charges(charge_ctx, blocks, origin_m):
    """Projected charge (C) on every pixel block (see the block_charges of each charge type)."""
    t = get_charge_type(charge_ctx["kind"])
    if "area_factor" in charge_ctx:
        return ChargeType.block_charges(t, charge_ctx, blocks, origin_m)
    return t.block_charges(charge_ctx, blocks, origin_m)
