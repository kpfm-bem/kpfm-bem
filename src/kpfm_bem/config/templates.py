# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Universidad de Murcia
# Authors: Elisa Palacios-Lidón and Andrés M. Somoza
"""The configuration templates CONFIG_BASIC.py and CONFIG_ADVANCED.py, generated from the schema."""
from pathlib import Path

from kpfm_bem.config.schema import SECTION_DOCS, all_options, option_doc

HEADER = {
    "basic": '''"""kpfm-bem configuration: the essential options.

Run with, for example:
    kpfm-bem image CONFIG_BASIC.py
Every option not set here takes its default.  CONFIG_ADVANCED.py (also written by
`kpfm-bem init`) lists all the options, including those that trade accuracy for speed;
any of them can be copied into this file.  Relative paths are relative to this file.
"""
''',
    "advanced": '''"""kpfm-bem configuration: all the options, with their defaults.

Run with, for example:
    kpfm-bem image CONFIG_ADVANCED.py
Delete the options you do not need: every option not set takes its default.  The
sections after "Computer" control accuracy and speed; see the manual, "Accuracy and how
to check it".  Relative paths are relative to this file.
"""
''',
}


def template_text(level):
    order = {name: i for i, name in enumerate(SECTION_DOCS)}
    opts = sorted((o for o in all_options() if level == "advanced" or o.level == "basic"),
                  key=lambda o: order.get(o.section, len(order)))
    lines = [HEADER[level]]
    section = None
    for o in opts:
        if o.section != section:
            section = o.section
            lines += ["", "# " + "="*94, f"# {section.upper()}"]
            lines += [f"# {t}" for t in SECTION_DOCS.get(section, "").split("\n") if t]
            lines += ["# " + "="*94]
        doc = option_doc(o)
        if doc:
            lines += [f"# {t}" for t in doc.split("\n")]
        lines.append(f"{o.name} = {o.default!r}")
    return "\n".join(lines) + "\n"


def write_templates(folder, overwrite=False):
    """Write CONFIG_BASIC.py and CONFIG_ADVANCED.py into folder; returns the paths written."""
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    out = []
    for level, name in (("basic", "CONFIG_BASIC.py"), ("advanced", "CONFIG_ADVANCED.py")):
        p = folder/name
        if p.exists() and not overwrite:
            raise FileExistsError(f"{p} exists (use --force to overwrite)")
        p.write_text(template_text(level), encoding="utf-8")
        out.append(p)
    return out
