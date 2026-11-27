# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Universidad de Murcia
# Authors: Elisa Palacios-Lidón and Andrés M. Somoza
"""Reading a configuration file.

A configuration file is Python: it sets any subset of the options of config/schema.py as
upper-case names (NAME = value); every other option takes its default.  Names that start with
"_" are private to the file (helper values) and ignored; any other upper-case name must be an
option, so that a misspelt name stops the run instead of being silently ignored.  Relative
paths are relative to the folder of the file.
"""
import copy
import difflib
import os
import sys
from pathlib import Path
from types import SimpleNamespace

from kpfm_bem.config.schema import all_options


class ConfigError(ValueError):
    pass


class Config(SimpleNamespace):
    """All the options (upper-case attributes) of a run, plus CONFIG_FILE and CONFIG_DIR."""

    def settings(self):
        from kpfm_bem.config.options import config_dict
        return config_dict(self)


def user_cache_dir():
    """Per-user cache folder of kpfm-bem (flat-film reference caches)."""
    if sys.platform.startswith("win"):
        base = Path(os.environ.get("LOCALAPPDATA", Path.home()/"AppData"/"Local"))/"kpfm-bem"/"Cache"
    elif sys.platform == "darwin":
        base = Path.home()/"Library"/"Caches"/"kpfm-bem"
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME", Path.home()/".cache"))/"kpfm-bem"
    return base


def _read(path):
    ns = {"__file__": str(path), "__name__": "kpfm_bem_config"}
    # utf-8-sig: also files saved "UTF-8 with BOM" (Windows PowerShell 5.1, some editors)
    try:
        code = compile(Path(path).read_text(encoding="utf-8-sig"), str(path), "exec")
    except SyntaxError as e:
        raise ConfigError(f"{path}, line {e.lineno}: {e.msg}" + (f"\n  {e.text.strip()}" if e.text else "")) from None
    except UnicodeDecodeError as e:
        raise ConfigError(f"{path}: not a UTF-8 text file ({e.reason} at byte {e.start}); save it as UTF-8") from None
    exec(code, ns)
    return {k: v for k, v in ns.items() if k.isupper() and not k.startswith("_")}


def _check_names(user, path):
    known = {o.name for o in all_options()}
    errors = []
    for name in user:
        if name not in known:
            close = difflib.get_close_matches(name, known, n=3, cutoff=0.6)
            errors.append(f"unknown option {name}" + (f" (did you mean {' or '.join(close)}?)" if close else ""))
    if errors:
        raise ConfigError(f"{path}:\n  " + "\n  ".join(errors))
    return user


def load_config(path=None, **overrides):
    """The configuration of a file (None: all defaults), with optional overrides given as
    keyword arguments (option names in any case: gap_nm=5.0 or GAP_NM=5.0)."""
    values = {o.name: copy.deepcopy(o.default) for o in all_options()}
    if path is not None:
        path = Path(path).resolve()
        values.update(_check_names(_read(path), path))
        base = path.parent
    else:
        base = Path.cwd()
    if overrides:
        values.update(_check_names({k.upper(): v for k, v in overrides.items()}, "overrides"))
    return Config(**values, CONFIG_FILE=(str(path) if path else None), CONFIG_DIR=str(base))
