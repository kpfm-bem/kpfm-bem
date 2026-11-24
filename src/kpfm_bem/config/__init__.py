# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Universidad de Murcia
# Authors: Elisa Palacios-Lidón and Andrés M. Somoza
"""Configuration of a run: the options (schema.py), reading a configuration file (loader.py) and the
templates (templates.py)."""
from kpfm_bem.config.loader import Config, ConfigError, load_config

__all__ = ["Config", "ConfigError", "load_config"]
