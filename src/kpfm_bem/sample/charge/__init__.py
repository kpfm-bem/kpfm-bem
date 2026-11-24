# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Universidad de Murcia
# Authors: Elisa Palacios-Lidón and Andrés M. Somoza
"""Surface charge (CHARGE_TYPE); see base.py for how to add a charge type."""
from kpfm_bem.sample.charge.base import (QE, ChargeType, _block_charges, apply_grid_kernel_projection, area_factor_at,
                                         available_charge_types, build_charge_projection, charge_context,
                                         charge_density_at, charge_grid_density, get_charge_type,
                                         local_projected_density, pixel_charge_projection, register)
from kpfm_bem.sample.charge import point, disk, gaussian, dipole, raster    # noqa: F401  (register)

__all__ = ["QE", "ChargeType", "_block_charges", "apply_grid_kernel_projection", "area_factor_at",
           "available_charge_types", "build_charge_projection", "charge_context", "charge_density_at",
           "charge_grid_density", "get_charge_type", "local_projected_density", "pixel_charge_projection", "register"]
