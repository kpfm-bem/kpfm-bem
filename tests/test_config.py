# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Universidad de Murcia
# Authors: Elisa Palacios-Lidón and Andrés M. Somoza
"""Configuration: defaults, files, templates and the checks of option names."""
import pytest

from kpfm_bem.config import ConfigError, load_config
from kpfm_bem.config.schema import all_options
from kpfm_bem.config.templates import template_text, write_templates


def _settings(C):
    s = C.settings()
    for k in ("config_dir", "config_file"):
        s.pop(k, None)
    return s


def test_defaults_load():
    cfg = load_config().settings()
    assert cfg["solution_method"] == "full_bem"
    assert len({o.name for o in all_options()}) == len(all_options())


def test_templates_are_interchangeable(tmp_path):
    """CONFIG_BASIC.py and CONFIG_ADVANCED.py as written by `kpfm-bem init` both give the defaults."""
    basic, advanced = write_templates(tmp_path)
    ref = _settings(load_config())
    assert _settings(load_config(basic)) == ref
    assert _settings(load_config(advanced)) == ref


def test_advanced_template_lists_every_option():
    text = template_text("advanced")
    for o in all_options():
        assert f"\n{o.name} = " in text


def test_init_does_not_overwrite(tmp_path):
    write_templates(tmp_path)
    with pytest.raises(FileExistsError):
        write_templates(tmp_path)
    write_templates(tmp_path, overwrite=True)


def test_misspelt_option_is_an_error(tmp_path):
    p = tmp_path/"CONFIG.py"
    p.write_text("GAP_MN = 5.0\n_HELPER = 3\n")
    with pytest.raises(ConfigError, match="did you mean GAP_NM"):
        load_config(p)


def test_private_names_are_ignored(tmp_path):
    p = tmp_path/"CONFIG.py"
    p.write_text("_R = 20.0\nTIP_RADIUS_NM = _R\n")
    assert load_config(p).settings()["tip_radius_nm"] == 20.0


def test_overrides():
    assert load_config(gap_nm=4.0).settings()["gap_nm"] == 4.0
    with pytest.raises(ConfigError):
        load_config(gap_mn=4.0)


def test_relative_paths_are_relative_to_the_file(tmp_path):
    (tmp_path/"sub").mkdir()
    p = tmp_path/"sub"/"CONFIG.py"
    p.write_text('CHARGE_FILE = "sigma.npy"\n')
    assert load_config(p).settings()["charge_file"] == str((tmp_path/"sub"/"sigma.npy").resolve())


def test_run_signature_follows_the_input_files(tmp_path):
    from kpfm_bem.config.options import run_signature
    f = tmp_path/"charge.npy"
    f.write_bytes(b"first")
    cfg = load_config(charge_file=str(f)).settings()
    sig = run_signature(cfg)
    assert run_signature(cfg) == sig
    assert run_signature(dict(cfg, save_png=not cfg["save_png"])) == sig     # presentation only
    assert run_signature(dict(cfg, pixel_kappa=0.07)) != sig                 # discretization
    f.write_bytes(b"other")                                                  # same name, same settings
    assert run_signature(cfg) != sig
    f.write_bytes(b"first")
    assert run_signature(cfg) == sig


def test_run_signature_without_input_files_ignores_their_hashes():
    from kpfm_bem.config.options import input_file_hashes
    assert input_file_hashes(load_config().settings()) == {}
