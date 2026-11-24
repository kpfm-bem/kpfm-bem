# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Universidad de Murcia
# Authors: Elisa Palacios-Lidón and Andrés M. Somoza
"""kpfm-bem build-cache: build the flat-film reference cache of a configuration now."""
import json

import numpy as np

from kpfm_bem.bem.flat_cache import (ensure_flat_cache, evaluate_flat_capacitance_cache, flat_cache_offsets_auto,
                                     resolve_flat_cache_offsets)
from kpfm_bem.cli.scan import image_axes
from kpfm_bem.run.preflight import validate_common


def run(C):
    cfg = C.settings()
    if flat_cache_offsets_auto(cfg):
        # 'auto' heights depend on the scan; use the configured image grid
        cfg = resolve_flat_cache_offsets(cfg, image_axes(cfg)[2])
        print("FLAT_CACHE_OFFSETS_NM = 'auto': heights for the configured image grid:",
              list(cfg["flat_cache_offsets_nm"]))
    report = validate_common(cfg)
    if report["errors"]:
        for msg in report["errors"]:
            print("ERROR:", msg)
        raise SystemExit(1)
    path, cache, built = ensure_flat_cache(cfg, force_rebuild=True, verbose=True)
    print("\nFlat cache ready")
    print("File:", path)
    print("Offsets h (nm):", np.asarray(cache["offsets_nm"]))
    cap0 = evaluate_flat_capacitance_cache(cache, 0.0)
    print("Flat film at h = 0:")
    print("  C       = %.12e F" % cap0["C_F"])
    print("  Cprime  = %.12e F/m" % cap0["Cprime_F_per_m"])
    print("  Csecond = %.12e F/m^2" % cap0["Csecond_F_per_m2"])
    print("Physics:")
    print(json.dumps(cache["physics"], indent=2))
