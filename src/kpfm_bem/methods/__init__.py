# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Universidad de Murcia
# Authors: Elisa Palacios-Lidón and Andrés M. Somoza
"""Solution methods (SOLUTION_METHOD): full BEM and zero, first and second order in the topography.

Each method is described by a Method entry of METHODS: its properties and the functions that run
it, given as "module:function" and imported only when used.  A method either solves the scan
point by point in the worker pool (point_delta: DeltaV of one tip position, with the flat
references added by methods/full_bem.py) or all points at once (whole_scan: run_scan returns the
result rows of the whole scan).

To add a method: implement it in a module of this package and add a Method entry below.
"""
from dataclasses import dataclass
import importlib


@dataclass(frozen=True)
class Method:
    name: str
    description: str
    order: int | None                   # perturbative order in the topography (0: flat film only); None = full BEM
    whole_scan: bool                    # all points at once (run_scan) or point by point (point_delta)
    run: str                            # run_scan(points, cfg, physics, spline, pixel_nm, origin_m, charge_ctx)
                                        # or point_delta(px_nm, py_nm, hp_m, physics, cfg, modes, save_kernel)
    init_worker: str | None = None      # extra worker initialization: f(cfg)
    spectroscopy: bool = False          # vertical spectroscopy available
    kernels: bool = False               # provides the point kernels (SAVE_KERNEL_INDICES)
    kernel_grid_charge: bool = False    # the charge acts through the kernel grid (+-KERNEL_HALF_WIDTH_NM)

    def function(self, which="run"):
        path = getattr(self, which)
        module, name = path.split(":")
        return getattr(importlib.import_module(module), name)


METHODS = {m.name: m for m in (
    Method("full_bem", "full (non-perturbative) BEM at every point", None, False,
           "kpfm_bem.methods.full_bem:point_delta", spectroscopy=True, kernels=True, kernel_grid_charge=True),
    Method("zero_order_fft", "flat film only (no topography, V_rough = V_B), all points at once by FFT", 0, True,
           "kpfm_bem.methods.zero_order_fft:run_image", kernel_grid_charge=True),
    Method("first_order_fft", "first order in the topography, all points at once by FFT correlations", 1, True,
           "kpfm_bem.methods.first_order_fft:run_image"),
    Method("first_order_real_space", "the same first order point by point (mainly for validation)", 1, False,
           "kpfm_bem.methods.first_order:point_delta",
           init_worker="kpfm_bem.methods.first_order:_init_first_order_worker"),
    Method("second_order_fft", "first plus second order in the topography (FFT, local windows)", 2, True,
           "kpfm_bem.methods.first_order_fft:run_image"),
)}
ALIASES = {"full": "full_bem"}


def get_method(name):
    m = str(name).strip().lower()
    m = ALIASES.get(m, m)
    if m not in METHODS:
        raise ValueError(f"SOLUTION_METHOD must be one of {tuple(METHODS)} (got {m!r})")
    return METHODS[m]
