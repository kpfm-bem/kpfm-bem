# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Universidad de Murcia
# Authors: Elisa Palacios-Lidón and Andrés M. Somoza
"""The documents generated from the program are up to date."""
from pathlib import Path

from kpfm_bem.cli import options_markdown

ROOT = Path(__file__).resolve().parents[1]


def test_options_reference_is_up_to_date():
    """docs/manual/options.md is `kpfm-bem options --markdown > docs/manual/options.md`."""
    assert (ROOT/"docs"/"manual"/"options.md").read_text(encoding="utf-8") == options_markdown()


def test_every_python_file_has_the_license_header():
    """SPDX identifier, copyright and authors at the top of every Python file of the package."""
    files = [p for d in ("src", "tests", "tools") for p in (ROOT/d).rglob("*.py")]
    head = "# SPDX-License-Identifier: GPL-3.0-or-later\n# Copyright (C) 2026 Universidad de Murcia\n"
    missing = [str(p.relative_to(ROOT)) for p in files if head not in p.read_text(encoding="utf-8")[:300]]
    assert not missing, missing
