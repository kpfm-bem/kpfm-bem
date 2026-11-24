# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Universidad de Murcia
# Authors: Elisa Palacios-Lidón and Andrés M. Somoza
"""Validation of an installation: `kpfm-bem validate [NAME ...]` (default: quick).

Each validation is a module with main(argv) that prints PASS/FAIL and exits with 1 on failure."""
VALIDATIONS = {
    "regression": ("kpfm_bem.validation.regression", "production path vs a frozen reference", "seconds"),
    "axisymmetric": ("kpfm_bem.validation.axisymmetric", "axisymmetric flat-film solver vs exact solutions and the far-kernel sum rule", "~1 min"),
    "exact": ("kpfm_bem.validation.exact", "3D solver vs exact solutions (flat film)", "~1 min"),
    "pixel": ("kpfm_bem.validation.pixel", "pixel sample mesh, also with the 10 um cone", "~2 min"),
    "perturbative": ("kpfm_bem.validation.perturbative", "first and second order vs the full BEM", "~11 min"),
    "extended": ("kpfm_bem.validation.extended", "charge rasters and charge far from the tip", "~1.5 min"),
}
GROUPS = {"quick": ("regression", "axisymmetric"), "all": tuple(VALIDATIONS)}
