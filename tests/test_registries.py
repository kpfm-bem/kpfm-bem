# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Universidad de Murcia
# Authors: Elisa Palacios-Lidón and Andrés M. Somoza
"""Registries of tips, surfaces, charge types and solution methods."""
import numpy as np
import pytest

from kpfm_bem.methods import METHODS, get_method
from kpfm_bem.sample.charge import available_charge_types, get_charge_type
from kpfm_bem.sample.surfaces import available_surfaces, get_surface
from kpfm_bem.tips import available_tips, get_tip, resolve_tip, tip_profile


def test_builtin_types_are_registered():
    assert {"sphere", "sphere_cone"} <= set(available_tips())
    assert {"flat", "gaussian_bump", "composite", "gaussian_random"} <= set(available_surfaces())
    assert {"point", "disk", "gaussian", "dipole", "file"} <= set(available_charge_types())
    assert set(METHODS) == {"full_bem", "zero_order_fft", "first_order_fft", "first_order_real_space", "second_order_fft"}


def test_unknown_names_are_errors():
    for get in (get_tip, get_surface, get_charge_type, get_method):
        with pytest.raises(ValueError):
            get("no_such_type")


def test_aliases():
    tip, params = resolve_tip("sphere_cone_lid")
    assert tip.NAME == "sphere_cone" and params["cone_top"] == "lid"
    assert get_method("full").name == "full_bem"
    assert get_surface("sum").NAME == "composite"


@pytest.mark.parametrize("name", sorted(METHODS))
def test_method_entry_points_import(name):
    assert callable(get_method(name).function())


@pytest.mark.parametrize("name", ["sphere", "sphere_cone", "sphere_cone_lid"])
def test_tip_profiles(name):
    """Profiles start at the apex on the axis, are continuous, and the apex is a sphere of radius R."""
    R = 15e-9
    tip, params = resolve_tip(name)
    params = dict({k: v for k, v in tip.OPTIONS.items()}, **params)
    p = tip_profile(name, R, params)
    r0, z0, _ = p.segments[0][3](0.0)
    assert abs(r0) < 1e-15 and abs(z0) < 1e-15
    for (s0, s1, _, fn), (t0, _, _, gn) in zip(p.segments[:-1], p.segments[1:]):
        assert s1 == pytest.approx(t0)
        assert np.allclose(fn(s1-s0)[:2], gn(0.0)[:2], atol=1e-12)
    u = np.linspace(0.0, 0.2*R, 5)
    r, z, _ = p.segments[0][3](u)
    assert np.allclose(r**2+(z-R)**2, R**2, rtol=1e-12)
