# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Universidad de Murcia
# Authors: Elisa Palacios-Lidón and Andrés M. Somoza
"""kpfm-bem check: installation, configuration and preflight of the configured tasks (no BEM solve)."""
import sys

from kpfm_bem.bem.flat_cache import flat_cache_offsets_auto, flat_cache_path_for_config
from kpfm_bem.cli.scan import image_axes, profile_points, spectroscopy_gaps
from kpfm_bem.methods import get_method
from kpfm_bem.run.preflight import preflight_full_bem_points, preflight_spectroscopy, validate_common


def run(C):
    import kpfm_bem
    print("="*78)
    print(f"kpfm-bem {kpfm_bem.__version__} -- installation and configuration check")
    print("="*78)
    print("Python:", sys.version.replace("\n", " "))
    for m in ["numpy", "scipy", "pandas", "matplotlib", "numba", "threadpoolctl"]:
        mod = __import__(m)
        print(f"[OK] {m:14s} {getattr(mod, '__version__', '')}")
    cfg = C.settings()
    print("\nConfiguration:", C.CONFIG_FILE or "defaults (no file)")
    report = validate_common(cfg)
    print("KPFM mode:", cfg["kpfm_mode"])
    print("Solution method:", cfg["solution_method"])
    print("Tip geometry:", cfg["tip_geometry"])
    print("Workers x Numba x BLAS:", cfg["n_workers"], "x", cfg["numba_threads_per_worker"], "x",
          cfg["blas_threads_per_worker"])
    if flat_cache_offsets_auto(cfg):
        print("Flat cache: heights chosen from each scan (FLAT_CACHE_OFFSETS_NM = 'auto'), built automatically "
              f"in {cfg['flat_cache_dir']}" if cfg["auto_build_flat_cache"] else
              "[WARN] FLAT_CACHE_OFFSETS_NM = 'auto' needs AUTO_BUILD_FLAT_CACHE = True")
    else:
        p = flat_cache_path_for_config(cfg)
        print("Expected flat cache:", p)
        if p.exists():
            print("[OK] cache file exists (strict compatibility is checked at run time)")
        elif cfg["use_flat_cache"] and cfg["auto_build_flat_cache"]:
            print("[OK] cache absent; it will be built automatically on first run")
        elif cfg["use_flat_cache"]:
            print("[WARN] cache missing and automatic build is disabled")
    for msg in report["warnings"]:
        print("[WARN]", msg)
    if report["errors"]:
        for msg in report["errors"]:
            print("[ERROR]", msg)
        raise SystemExit(1)
    print("\nPreflight of the configured tasks (no BEM solve):")
    preflight_full_bem_points(profile_points(cfg)[0], cfg, label="profile", verbose=True)
    preflight_full_bem_points(image_axes(cfg)[2], cfg, label="image", verbose=True)
    if get_method(cfg["solution_method"]).spectroscopy:
        preflight_spectroscopy(spectroscopy_gaps(cfg), float(cfg["spectroscopy_x_nm"]), float(cfg["spectroscopy_y_nm"]),
                               cfg, verbose=True)
    print("\n[PASS] Installation and configuration checks passed.")
