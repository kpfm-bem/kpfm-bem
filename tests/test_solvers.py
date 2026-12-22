# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Universidad de Murcia
# Authors: Elisa Palacios-Lidón and Andrés M. Somoza
"""The solvers on small cases: exact solutions, invariances and the frozen regression reference."""
import numpy as np
import pytest

from kpfm_bem.bem import axisymmetric as bs
from kpfm_bem.config import load_config
from kpfm_bem.config.options import _physics
from kpfm_bem.run.tasks import run_full_bem_points

from conftest import rows_by_key

V = ("VB_AM_V", "Vrough_AM_V", "VB_FM_V", "Vrough_FM_V")
C = ("C_B_F", "C_rough_F", "Cprime_B_F_per_m", "Cprime_rough_F_per_m", "Csecond_B_F_per_m2", "Csecond_rough_F_per_m2")


@pytest.mark.parametrize("case", ["eps_inf", "film"])
def test_axisymmetric_vs_exact(case):
    """Flat-film solver against the sphere-plane series (eps_r -> inf) and the layered-Green MFS."""
    from kpfm_bem.validation.axisymmetric import TOL_PCT, job
    B = bs.BOR_DEFAULTS
    _, rows, _ = job(((15.0, 7.0), case, ((B["kappa_tip"], B["kappa_film"], B["n_gauss"]),)))
    errors = rows[0][3]
    assert max(abs(e) for e in errors.values()) < TOL_PCT, errors


def test_axisymmetric_fm_kernel_is_smooth():
    """The FM kernel on the axis does not jump when the film thickness changes by 1e-6 nm
    (rounding noise of the unequilibrated system reached 1e-2)."""
    ph = _physics(load_config(tip_geometry="sphere").settings())
    K = []
    for h in (0.0, 1e-6):
        sysm, sol = bs.flat_solution(ph, h)
        K.append(sysm.density(sol, "FM", np.array([0.0, 20e-9])))
    assert np.allclose(K[0], K[1], rtol=1e-6, atol=0.0)


def test_full_bem_flat_topography(compact_cfg):
    """On a flat sample V_rough is V_B exactly (the pair of rough and local-flat solves cancels)."""
    rows, _ = run_full_bem_points(np.array([[0.0, 0.0], [17.0, -5.0]]), compact_cfg(surface_type="flat"), "out")
    r = rows_by_key(rows, *V)
    assert np.array_equal(r["Vrough_AM_V"], r["VB_AM_V"])
    assert np.array_equal(r["Vrough_FM_V"], r["VB_FM_V"])


def test_full_bem_symmetry(compact_cfg):
    """Centred bump and charge: mirror tip positions give the same V."""
    rows, _ = run_full_bem_points(np.array([[12.0, 0.0], [-12.0, 0.0], [0.0, 12.0]]), compact_cfg(), "out")
    r = rows_by_key(rows, *V)
    for k in V:
        assert r[k][1] == pytest.approx(r[k][0], rel=2e-4)
        assert r[k][2] == pytest.approx(r[k][0], rel=2e-4)


def test_regression_reference():
    """The production path against the frozen compact reference (`kpfm-bem validate regression`)."""
    from kpfm_bem.validation import regression
    regression.main([])


@pytest.mark.parametrize("method", ["first_order_real_space", "first_order_fft", "second_order_fft"])
def test_perturbative_flat_topography(compact_cfg, method):
    pts = np.array([[0.0, 0.0], [10.0, 6.0]])
    cfg = compact_cfg(surface_type="flat", solution_method=method, lx_nm=660.0, ly_nm=660.0,
                      topography_nx=331, topography_ny=331, first_order_fft_delta=2.0, second_order_half_nm=50.0)
    rows, _ = run_full_bem_points(pts, cfg, "out")
    r = rows_by_key(rows, *V)
    assert np.array_equal(r["Vrough_AM_V"], r["VB_AM_V"])
    assert np.array_equal(r["Vrough_FM_V"], r["VB_FM_V"])


@pytest.mark.parametrize("charge", ["gaussian", "disk", "point"])
def test_zero_order_vs_full_bem(compact_cfg, charge):
    """zero_order_fft gives the V_B and C of the full BEM, on the kernel lattice (a 2 nm grid of
    points) and off it (interpolated), and V_rough = V_B."""
    grid = np.array([[x, y] for y in (-4.0, 0.0, 4.0) for x in (-6.0, -2.0, 2.0)])
    off = np.array([[0.7, -0.3], [13.1, 5.9]])
    kw = dict(charge_type=charge, charge_x_nm=3.0, charge_radius_nm=10.0, charge_scale_nm=8.0)
    full, _ = run_full_bem_points(np.vstack([grid, off]), compact_cfg(**kw), "full")
    zg, _ = run_full_bem_points(grid, compact_cfg(solution_method="zero_order_fft", **kw), "zg")
    zo, _ = run_full_bem_points(off, compact_cfg(solution_method="zero_order_fft", **kw), "zo")
    f, z = rows_by_key(full, *V, *C), rows_by_key(zg+zo, *V, *C)
    for k in ("VB_AM_V", "VB_FM_V"):
        assert np.allclose(z[k][:9], f[k][:9], rtol=1e-9, atol=0.0), k
        assert np.allclose(z[k][9:], f[k][9:], rtol=2e-4, atol=0.0), k
        assert np.array_equal(z[k], z[k.replace("VB", "Vrough")])
    for k in ("C_B_F", "Cprime_B_F_per_m", "Csecond_B_F_per_m2"):
        assert np.allclose(z[k], f[k], rtol=1e-12), k


def test_surface_density_flat_film_matches_zero_order(compact_cfg):
    """With CHARGE_DENSITY_REFERENCE = "surface" the V_B of the full BEM (kernel-grid projection)
    and of zero_order_fft (lattice) use the same projected charge."""
    grid = np.array([[x, 0.0] for x in (-6.0, -2.0, 2.0)])
    kw = dict(charge_density_reference="surface", charge_scale_nm=20.0)
    full, _ = run_full_bem_points(grid, compact_cfg(**kw), "full")
    zero, _ = run_full_bem_points(grid, compact_cfg(solution_method="zero_order_fft", **kw), "zero")
    proj, _ = run_full_bem_points(grid, compact_cfg(solution_method="zero_order_fft", charge_scale_nm=20.0), "proj")
    f, z, p = rows_by_key(full, *V), rows_by_key(zero, *V), rows_by_key(proj, *V)
    for k in ("VB_AM_V", "VB_FM_V"):
        assert np.allclose(z[k], f[k], rtol=1e-9, atol=0.0), k
        assert not np.allclose(z[k], p[k], rtol=1e-6, atol=0.0), k     # the bump adds charge


@pytest.mark.slow
def test_perturbative_validation():
    """First and second order against the full BEM (`kpfm-bem validate perturbative`, ~11 min on 4 cores)."""
    from kpfm_bem.validation import perturbative
    perturbative.main([])


def test_changed_input_file_is_not_taken_from_the_checkpoints(compact_cfg, tmp_path):
    f = tmp_path/"charge.npy"
    x = np.linspace(-100.0, 100.0, 101)
    sigma = 2e-4*np.exp(-(x[:, None]**2+x[None, :]**2)/(2*15.0**2))
    np.save(f, sigma)
    cfg = compact_cfg(charge_type="file", charge_file=str(f), charge_file_lx_nm=202.0, charge_file_ly_nm=202.0,
                      resume=True, n_workers=1)
    pts = np.array([[0.0, 0.0]])
    first, _ = run_full_bem_points(pts, cfg, "out")
    same, _ = run_full_bem_points(pts, cfg, "out")
    assert not first[0]["cached"] and same[0]["cached"]
    np.save(f, 2*sigma)
    changed, _ = run_full_bem_points(pts, cfg, "out")
    assert not changed[0]["cached"]
    assert changed[0]["VB_AM_V"] == pytest.approx(2*first[0]["VB_AM_V"], rel=1e-9)


@pytest.mark.parametrize("budget, status", [(1e12, "within_tolerance"), (1.0, "memory_limit")])
def test_auto_window_reports_its_outcome(monkeypatch, budget, status):
    from types import SimpleNamespace
    from kpfm_bem.methods import second_order_fft as so2
    # stubs: a correction with a 1/R^2 tail and window matrices of R / 100 nm bytes
    window = {}
    def points(P, *a, **k):
        window["R"] = a[5]
        return None, None, None, None
    monkeypatch.setattr(so2, "second_order_points", points)
    monkeypatch.setattr(so2, "corrections", lambda *a: {"AM": np.full(1, 1.0-(100e-9/(window["R"]*1e-9))**2)})
    monkeypatch.setattr(so2, "_matrix_bytes", lambda TF, R, d, h: R/1e-7)
    monkeypatch.setattr("kpfm_bem.runtime.available_memory_bytes", lambda: 2*budget)
    P = np.array([[0.0, 0.0], [4.0, 0.0], [8.0, 0.0]])
    spline = SimpleNamespace(h=lambda x, y: np.zeros_like(x))
    R, report = so2.auto_window(P, {}, None, spline, {"kind": "gaussian"}, 2.0, {"AM": np.ones(3)}, {"AM": 1.0},
                                tol=5e-2, verbose=False)
    assert report["status"] == status
    assert report["tolerance"] == 5e-2
    assert R == pytest.approx(506.25 if status == "within_tolerance" else 100.0)
    if status == "within_tolerance":
        assert report["estimated_error"] <= 5e-2
    else:
        assert report["estimated_error"] is None and "WARNING" in report["log"][-1]


def test_second_order_window_in_the_run_summary():
    from kpfm_bem.run.tasks import _second_order_window
    rows = [{"valid": False}, {"second_order_window_status": "memory_limit", "second_order_half_nm": 759.0,
                               "second_order_window_error": 2e-3, "second_order_window_tolerance": 5e-4}]
    assert _second_order_window([{"valid": True}]) is None
    assert _second_order_window(rows) == {"half_nm": 759.0, "status": "memory_limit",
                                          "estimated_error": 2e-3, "tolerance": 5e-4}


def _sine_cfg(compact_cfg, amplitude, **kw):
    return compact_cfg(surface_type="sine2d", surface_amplitude_nm=amplitude, surface_wavelength_nm=80.0,
                       charge_scale_nm=15.0, **kw)


def test_perturbative_orders_scale_with_the_amplitude(compact_cfg):
    """The first order is linear and the second order quadratic in the topography."""
    pts = np.array([[0.0, 0.0], [10.0, 0.0]])
    rows = [rows_by_key(run_full_bem_points(pts, _sine_cfg(compact_cfg, a, solution_method="second_order_fft",
                                                           second_order_half_nm=50.0, lx_nm=660.0, ly_nm=660.0,
                                                           topography_nx=331, topography_ny=331, first_order_fft_delta=2.0),
                                          f"a{a}")[0],
                        "dV1_AM_V", "dV1_FM_V", "dV2_AM_V", "dV2_FM_V") for a in (1.0, 2.0)]
    for m in ("AM", "FM"):
        assert np.allclose(rows[1][f"dV1_{m}_V"], 2*rows[0][f"dV1_{m}_V"], rtol=1e-9), m
        assert np.allclose(rows[1][f"dV2_{m}_V"], 4*rows[0][f"dV2_{m}_V"], rtol=1e-9), m


def test_flat_film_against_direct_integration(compact_cfg):
    """V_B of a smooth charge on the kernel grid against the integral of the axisymmetric density."""
    cfg = compact_cfg(solution_method="zero_order_fft", charge_scale_nm=5.0)
    pts = np.array([[0.0, 0.0], [6.0, 0.0], [10.0, 8.0]])
    r = rows_by_key(run_full_bem_points(pts, cfg, "out")[0], "VB_AM_V", "VB_FM_V")
    sysm, sol = bs.flat_solution(_physics(cfg), 0.0)
    s = 5e-9; gr, wr = np.polynomial.legendre.leggauss(80)
    rr = 4*s*(gr+1); wr = 4*s*wr
    th = 2*np.pi*(np.arange(128)+0.5)/128
    for m in ("AM", "FM"):
        for (x, y), v in zip(pts*1e-9, r[f"VB_{m}_V"]):
            dist = np.hypot(x+rr[:, None]*np.cos(th), y+rr[:, None]*np.sin(th))
            K = sysm.density(sol, m, dist.ravel()).reshape(dist.shape)
            direct = cfg["sigma0_C_m2"]*np.sum(wr*rr*np.exp(-0.5*(rr/s)**2)*K.sum(1))*(2*np.pi/128)
            assert v == pytest.approx(direct, rel=1e-4), m


def test_first_order_deep_images_on_a_polar_grid():
    """The field of the deep images of the tip charges, interpolated from a polar grid, matches the exact sum."""
    import types
    from kpfm_bem.methods.first_order import Film, TipFrame, _deep_images_field
    rng = np.random.default_rng(0)
    m = 200; z = 7e-9+np.geomspace(1e-9, 2e-6, m); ang = rng.uniform(0, 2*np.pi, m); rho = 15e-9+0.3*(z-7e-9)
    xc = np.stack([rho*np.cos(ang), rho*np.sin(ang), z], 1); q = rng.uniform(0.5, 1.5, m)
    tf = types.SimpleNamespace(film=Film(t=20e-9, eps_r=4.0), zI=0.0, DEEP_ALPHA=TipFrame.DEEP_ALPHA,
                               DEEP_NTH=TipFrame.DEEP_NTH)
    obs = rng.uniform(-1.2e-6, 1.2e-6, (60000, 2))
    grid = TipFrame._deep_field(tf, {"xc": xc}, q, obs)
    f = tf.film
    exact = _deep_images_field(np.ascontiguousarray(xc[:, :2]), q, np.ascontiguousarray(xc[:, 2]),
                               np.ascontiguousarray(obs), f.depth, f.cn)
    assert np.abs(grid-exact).max() < 1e-4*np.abs(exact).max()


def test_saved_kernels_and_checkpoints_at_the_end(compact_cfg):
    """Kernels go to their own checkpoint files, are reused by RESUME, and finish_run gathers them
    in kernels.npz and deletes the checkpoints."""
    from pathlib import Path
    from kpfm_bem.run.tasks import finish_run
    cfg = compact_cfg(resume=True, kpfm_mode="AM")
    pts = np.array([[0.0, 0.0], [10.0, 0.0], [20.0, 0.0]])
    first, _ = run_full_bem_points(pts, cfg, "out", save_kernel_indices=[0, 2])
    ck = Path("out")/"checkpoints"
    assert sorted(f.name for f in ck.iterdir()) == [
        "kernel_point_000000.npz", "kernel_point_000002.npz",
        "point_000000.npz", "point_000001.npz", "point_000002.npz"]
    assert "AM_KB" not in np.load(ck/"point_000000.npz").files
    again, _ = run_full_bem_points(pts, cfg, "out", save_kernel_indices=[0, 2])
    assert all(r["cached"] for r in again)
    (ck/"kernel_point_000002.npz").unlink()             # a lost kernel: that point is computed again
    third, _ = run_full_bem_points(pts, cfg, "out", save_kernel_indices=[0, 2])
    assert [r["cached"] for r in third] == [True, True, False]
    one = np.load(ck/"kernel_point_000002.npz")["AM_Krough"]
    path = finish_run("out", cfg, third, [0, 2])
    assert not ck.exists()
    z = np.load(path)
    n = int(cfg["kernel_n"])
    assert list(z["idx"]) == [0, 2] and list(z["x_nm"]) == [0.0, 20.0]
    assert z["AM_KB"].shape == z["AM_Krough"].shape == (2, n, n) and "FM_KB" not in z.files
    assert z["xk_nm"].shape == (n,) and z["xk_nm"][0] == -cfg["kernel_half_width_nm"]
    assert np.array_equal(z["AM_Krough"][1], one)
    assert np.all(np.isfinite(z["AM_Krough"])) and np.any(z["AM_KB"] != 0)
