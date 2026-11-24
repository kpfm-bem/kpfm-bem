# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Universidad de Murcia
# Authors: Elisa Palacios-Lidón and Andrés M. Somoza
"""Shared fixtures of the test suite.

Every test runs in its own temporary folder (the solvers write outputs/ relative to the working
directory), and the flat-film reference caches of the session go to a temporary cache folder
instead of the user's one.
"""
import json
from pathlib import Path

import numpy as np
import pytest

import kpfm_bem

REFERENCE = Path(kpfm_bem.__file__).parent/"validation"/"data"/"compact_reference.json"


@pytest.fixture(scope="session", autouse=True)
def _cache_dir(tmp_path_factory):
    cache = tmp_path_factory.mktemp("kpfm-bem-cache")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("kpfm_bem.config.loader.user_cache_dir", lambda: cache)
        yield cache


@pytest.fixture(autouse=True)
def _in_tmp(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def compact_cfg():
    """Settings of the small regression case (sphere tip, Gaussian bump, Gaussian charge, one worker) with
    overrides."""
    from kpfm_bem.config import load_config

    over = json.loads(REFERENCE.read_text(encoding="utf-8"))["compact_overrides"]

    def make(**kw):
        cfg = load_config(tip_geometry="sphere").settings()
        cfg.update(over)
        cfg.update(resume=False, save_png=False, show_plots=False, progress_every=10**6)
        cfg.update(kw)
        return cfg
    return make


def rows_by_key(rows, *keys):
    return {k: np.array([r[k] for r in rows], float) for k in keys}
