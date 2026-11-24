# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Universidad de Murcia
# Authors: Elisa Palacios-Lidón and Andrés M. Somoza
"""Synthetic surfaces and charge densities."""
import numpy as np
import pytest

from kpfm_bem.config import load_config
from kpfm_bem.config.options import _kernel_grid_from_cfg
from kpfm_bem.sample.charge import charge_context, charge_density_at, local_projected_density
from kpfm_bem.sample.topography import analytic_height_nm


def test_gaussian_bump_height():
    h = analytic_height_nm("gaussian_bump", np.array([0.0, 15.0]), np.array([0.0, 0.0]), 3.0, 15.0, 100.0)
    assert h == pytest.approx([3.0, 3.0*np.exp(-0.5)])
    assert analytic_height_nm("flat", 10.0, -4.0, 3.0, 15.0, 100.0) == 0.0


def _total_charge(cfg):
    """Total charge (C) of the density as sampled on the kernel grid around its centre."""
    xk, yk = _kernel_grid_from_cfg(cfg)
    pixA = (xk[1]-xk[0])*(yk[1]-yk[0])*1e-18
    rho = local_projected_density(charge_context(cfg), cfg["charge_x_nm"], cfg["charge_y_nm"], xk, yk)
    return float(np.sum(rho))*pixA


def test_gaussian_charge_integral():
    cfg = load_config(charge_type="gaussian", charge_scale_nm=20.0, sigma0_C_m2=2e-4).settings()
    assert _total_charge(cfg) == pytest.approx(2e-4*2*np.pi*(20e-9)**2, rel=1e-6)


def test_disk_charge_integral():
    """The sub-pixel sampling of a sharp disk keeps its total charge."""
    cfg = load_config(charge_type="disk", charge_radius_nm=20.0, sigma0_C_m2=2e-4).settings()
    assert _total_charge(cfg) == pytest.approx(2e-4*np.pi*(20e-9)**2, rel=2e-3)


def test_dipole_is_neutral():
    cfg = load_config(charge_type="dipole").settings()
    assert abs(_total_charge(cfg)) < 1e-9*abs(cfg["sigma0_C_m2"])*(cfg["charge_scale_nm"]*1e-9)**2


def test_point_density_is_not_sampled():
    cfg = load_config(charge_type="point").settings()
    with pytest.raises(ValueError):
        charge_density_at(charge_context(cfg), 0.0, 0.0)


def test_surface_density_is_converted_to_projected():
    """CHARGE_DENSITY_REFERENCE = "surface": sigma sqrt(1 + |grad h|^2) everywhere (the flat film of
    V_B carries the same charge), 1 on a flat sample and outside the topography raster."""
    kw = dict(charge_type="gaussian", charge_scale_nm=30.0, surface_type="gaussian_bump",
              surface_amplitude_nm=3.0, surface_scale_nm=15.0)
    proj = charge_context(load_config(**kw).settings())
    surf = charge_context(load_config(charge_density_reference="surface", **kw).settings())
    x = np.array([15.0, 0.0, 800.0]); y = np.zeros(3)
    # slope of the bump at x = s: |dh/dx| = A/s exp(-1/2)
    J = np.sqrt(1.0+(3.0/15.0*np.exp(-0.5))**2)
    ratio = charge_density_at(surf, x, y)[:2]/charge_density_at(proj, x, y)[:2]
    assert ratio == pytest.approx([J, 1.0], rel=2e-3)
    flat = charge_context(load_config(charge_density_reference="surface", **dict(kw, surface_type="flat")).settings())
    assert np.array_equal(charge_density_at(flat, x, y), charge_density_at(proj, x, y))


def test_spline_evaluator_reaches_the_last_raster_cell():
    from kpfm_bem.bem import sample_mesh as pm
    xs = np.linspace(-10.0, 10.0, 21)
    X, Y = np.meshgrid(xs, xs)
    spl = pm.spline_surface(xs, xs, 0.1*X+0.2*Y)
    sp = spl.params((0.0, 0.0), 0.0, 100.0, 200.0, 0.0)
    for x, y in ((9.5, 9.5), (10.0, 10.0), (-10.0, -10.0)):
        assert pm.surf(spl.coef, sp, x, y)[0] == pytest.approx(0.1*x+0.2*y)
    assert np.isnan(pm.surf(spl.coef, sp, 10.5, 0.0)[0])
    assert np.isnan(pm.surf(spl.coef, sp, 0.0, -10.5)[0])


# ----------------------------------------------------------------------------- raster edges

def _edge_cfg(compact_cfg, **kw):
    # 1000 nm raster: with OUTSIDE_RASTER = "unknown" the points need 300 nm of it around them,
    # so |x|, |y| <= 199 nm (pixel centres at +-499 nm)
    return compact_cfg(image_x_min_nm=-300.0, image_x_max_nm=300.0, image_nx=13,
                       image_y_min_nm=-100.0, image_y_max_nm=100.0, image_ny=5,
                       profile_start_nm=(-300.0, 0.0), profile_end_nm=(300.0, 0.0), profile_n_points=13, **kw)


def test_image_and_profile_reduced_to_the_valid_points(compact_cfg, capsys):
    from kpfm_bem.cli.scan import image_axes, profile_points
    x, y, pts = image_axes(_edge_cfg(compact_cfg))
    assert x.tolist() == [-150.0, -100.0, -50.0, 0.0, 50.0, 100.0, 150.0] and len(y) == 5
    assert len(pts) == 7*5
    p, s, p0, p1 = profile_points(_edge_cfg(compact_cfg))
    assert p[:, 0] == pytest.approx(x) and s[0] == pytest.approx(150.0) and p0[0] == -300.0
    assert capsys.readouterr().out.count("WARNING") == 2
    x, y, pts = image_axes(_edge_cfg(compact_cfg, invalid_point_policy="nan"))     # the requested image
    assert len(x) == 13 and len(pts) == 13*5
    x, y, _ = image_axes(_edge_cfg(compact_cfg, outside_raster="model"))          # up to the raster edges
    assert len(x) == 13


def test_no_valid_point_is_an_error(compact_cfg):
    from kpfm_bem.cli.scan import image_axes
    with pytest.raises(ValueError, match="no image point"):
        image_axes(compact_cfg(image_x_min_nm=300.0, image_x_max_nm=400.0, image_nx=3))


def test_zero_order_needs_no_topography_margin(compact_cfg):
    from kpfm_bem.cli.scan import image_axes
    assert len(image_axes(_edge_cfg(compact_cfg, solution_method="zero_order_fft"))[0]) == 13


def test_point_list_without_margin_is_nan(compact_cfg):
    from kpfm_bem.run.tasks import run_full_bem_points
    res, _ = run_full_bem_points(np.array([[450.0, 0.0]]), compact_cfg(), "edge")
    assert not res[0]["valid"] and np.isnan(res[0]["VB_AM_V"])


@pytest.mark.parametrize("key", ["outside_raster", "invalid_point_policy"])
def test_old_edge_values_are_rejected(compact_cfg, key):
    from kpfm_bem.run.preflight import validate_common
    assert any(key.upper() in e for e in validate_common(compact_cfg(**{key: "error"}))["errors"])


def test_charge_raster_beyond_the_grid_is_added(compact_cfg, tmp_path):
    """A uniform charge raster much larger than the kernel grid, with cells much larger than the peak of
    the kernel (200 nm): the zero order adds the raster charge beyond the grid with the flat kernel, so V_B at
    the centre is sigma times the integral of K_B over the raster (zero outside it)."""
    from kpfm_bem.run.tasks import run_full_bem_points
    from kpfm_bem.config.options import _physics
    from kpfm_bem.sample.far import FarTables
    cfg = compact_cfg(solution_method="zero_order_fft", v_cpd_v=0.0, **_uniform_raster(tmp_path, 20000.0, pixel_nm=200.0))
    res, _ = run_full_bem_points(np.array([[0.0, 0.0]]), cfg, "cells")
    from scipy.integrate import quad
    T = FarTables(_physics(cfg)); L = 10000e-9
    assert res[0]["dVB_outside_AM_V"] > 0.0
    for m in ("AM", "FM"):
        f = T.radial(T.KB[m])                     # integral over the square: the disc of radius L and the corners
        I = quad(lambda r: 2*np.pi*r*f(r), 0.0, L, points=[1e-9, 1e-8, 1e-7, 1e-6], limit=500)[0] \
            + quad(lambda r: (2*np.pi-8*np.arccos(L/r))*r*f(r), L, np.sqrt(2)*L, limit=200)[0]
        assert res[0][f"VB_{m}_V"] == pytest.approx(1e-4*I, rel=1e-4), m


# ----------------------------------------------------------------------------- charge rasters

def _uniform_raster(tmp_path, side_nm, pixel_nm=10.0, sig=1e-4):
    n = int(round(side_nm/pixel_nm))
    f = tmp_path/f"q{n}.npy"
    np.save(f, np.full((n, n), sig))
    return dict(charge_type="file", charge_file=str(f), charge_file_lx_nm=side_nm, charge_file_ly_nm=side_nm)


def _random_raster(tmp_path, side_nm, pad=0, pixel_nm=10.0, sig=1e-4, xi_nm=40.0, seed=3):
    """A Gaussian random charge of zero mean, optionally padded with zeros (pad pixels on every side)."""
    n = int(round(side_nm/pixel_nm))
    k = 2*np.pi*np.fft.fftfreq(n, pixel_nm); KX, KY = np.meshgrid(k, k)
    q = np.real(np.fft.ifft2(np.fft.fft2(np.random.default_rng(seed).standard_normal((n, n)))*np.exp(-(KX**2+KY**2)*xi_nm**2/8)))
    q = sig*(q-q.mean())/q.std()
    q[[0, -1], :] = 0.0; q[:, [0, -1]] = 0.0              # the same charge with and without the padding
    q = np.pad(q, pad)
    f = tmp_path/f"r{n}_{pad}.npy"
    np.save(f, q)
    side = pixel_nm*q.shape[0]
    return dict(charge_type="file", charge_file=str(f), charge_file_lx_nm=side, charge_file_ly_nm=side)


def test_charge_raster_needs_square_pixels(compact_cfg, tmp_path):
    np.save(tmp_path/"q.npy", np.ones((100, 200)))
    cfg = compact_cfg(charge_type="file", charge_file=str(tmp_path/"q.npy"), charge_file_lx_nm=2000.0,
                      charge_file_ly_nm=2000.0)
    with pytest.raises(ValueError, match="square pixels"):
        charge_context(cfg)


def test_zero_padding_does_not_change_the_result(compact_cfg, tmp_path):
    """A random charge of zero mean as a 2.8 um raster (wider than the kernel grid) and padded with zeros to
    4.8 um: the same problem, so the same V_B and roughness effect, also on a bump as high as the gap (the
    tip height h_p = GAP_NM must not stop the run)."""
    from kpfm_bem.run.tasks import run_full_bem_points
    pts = np.array([[0.0, 0.0], [20.0, 0.0]])
    res = []
    for pad in (0, 100):
        cfg = compact_cfg(surface_amplitude_nm=7.0, gap_nm=7.0, **_random_raster(tmp_path, 2800.0, pad))
        res.append(run_full_bem_points(pts, cfg, f"pad_{pad}")[0])
    for a, b in zip(*res):
        assert a["h_nm"] > 2.5
        for m in ("AM", "FM"):
            ea = a[f"Vrough_{m}_V"]-a[f"VB_{m}_V"]; eb = b[f"Vrough_{m}_V"]-b[f"VB_{m}_V"]
            assert abs(a[f"dVrough_outside_{m}_V"]) > 0.0               # the charge beyond the grid counts
            assert b[f"VB_{m}_V"] == pytest.approx(a[f"VB_{m}_V"], rel=1e-6, abs=1e-3*abs(ea)), m
            assert eb == pytest.approx(ea, rel=2e-3), m


def test_mean_charge_warning(compact_cfg, tmp_path):
    from kpfm_bem.run.preflight import charge_mean_warning
    assert "mean" in charge_mean_warning(compact_cfg(**_uniform_raster(tmp_path, 1000.0)))
    assert charge_mean_warning(compact_cfg(**_random_raster(tmp_path, 1000.0))) is None
