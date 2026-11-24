# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Universidad de Murcia
# Authors: Elisa Palacios-Lidón and Andrés M. Somoza
"""kpfm-bem clean: delete the files the program regenerates by itself.

  checkpoints  one file per computed point (OUTPUT_DIR/*/checkpoints/point_*.npz, also those of
               convergence and benchmark); the results of finished runs stay in their CSV/NPZ files
  caches       flat-film reference caches (FLAT_CACHE_DIR, by default the user cache folder);
               rebuilt automatically when needed
  numba        compiled numerical kernels (*.nbi, *.nbc in the __pycache__ folders of the package);
               recompiled on the next run
  outputs      the run folders of OUTPUT_DIR (those with a run_summary.json, a convergence.json or a
               runtime_summary.json); NOT regenerable without computing again, deleted only on request

Without a category, checkpoints, caches and numba.  Only files of these kinds are deleted, so a
wrong OUTPUT_DIR cannot remove anything else.  The list and the total size are shown first, and
the deletion is confirmed unless --yes is given.
"""
import shutil
import sys
from pathlib import Path

CATEGORIES = ("checkpoints", "caches", "numba", "outputs")
DEFAULT = ("checkpoints", "caches", "numba")
RUN_MARKERS = ("run_summary.json", "convergence.json", "runtime_summary.json")


def _size(p):
    return p.stat().st_size if p.is_file() else sum(f.stat().st_size for f in p.rglob("*") if f.is_file())


def _human(n):
    for unit in ("B", "kB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n} B" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024


def targets(cfg, category):
    """The files (or, for outputs, the run folders) of one category."""
    out = Path(cfg["output_dir"])
    if category == "checkpoints":
        return sorted(f for d in out.rglob("checkpoints") if d.is_dir() for f in d.glob("*.npz")) if out.is_dir() else []
    if category == "caches":
        d = Path(cfg["flat_cache_dir"])
        return sorted(d.glob("flat_*.npz")) if d.is_dir() else []
    if category == "numba":
        import kpfm_bem
        root = Path(kpfm_bem.__file__).resolve().parent
        return sorted(f for f in root.rglob("__pycache__/*") if f.suffix in (".nbi", ".nbc"))
    if category == "outputs":
        if not out.is_dir():
            return []
        runs = {m.parent for name in RUN_MARKERS for m in out.rglob(name)}
        return sorted(r for r in runs if not any(p in runs for p in r.parents))      # outermost run folders
    raise ValueError(category)


def _where(cfg, category):
    if category in ("checkpoints", "outputs"):
        return str(Path(cfg["output_dir"]).resolve())
    if category == "caches":
        return str(Path(cfg["flat_cache_dir"]).resolve())
    import kpfm_bem
    return str(Path(kpfm_bem.__file__).resolve().parent)


def run(C, categories=(), yes=False, verbose=False):
    cfg = C.settings()
    cats = [c for c in CATEGORIES if c in categories] or list(DEFAULT)
    found = {c: targets(cfg, c) for c in cats}
    total = 0
    for c in cats:
        items = found[c]
        size = sum(_size(p) for p in items)
        total += size
        unit = "run folder(s)" if c == "outputs" else "file(s)"
        print(f"[{c}] {len(items)} {unit}, {_human(size)}  in {_where(cfg, c)}")
        if verbose or c == "outputs":
            for p in items:
                print(f"    {p}  ({_human(_size(p))})")
    if not any(found.values()):
        print("Nothing to delete.")
        return 0
    print(f"Total: {_human(total)}")
    if not yes:
        if not sys.stdin.isatty():
            print("Not deleted: run with --yes to delete without asking.")
            return 1
        if input("Delete these files? [y/N] ").strip().lower() not in ("y", "yes"):
            print("Nothing deleted.")
            return 1
    for c in cats:
        for p in found[c]:
            if p.is_dir():
                shutil.rmtree(p)
            else:
                p.unlink()
        if c == "checkpoints":
            for d in {p.parent for p in found[c]}:
                if d.is_dir() and not any(d.iterdir()):
                    d.rmdir()
    print("Deleted.")
    return 0
