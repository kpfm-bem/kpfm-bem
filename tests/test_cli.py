# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Universidad de Murcia
# Authors: Elisa Palacios-Lidón and Andrés M. Somoza
"""The kpfm-bem command."""
import pytest

from kpfm_bem.cli import main


def test_version(capsys):
    with pytest.raises(SystemExit) as e:
        main(["--version"])
    assert e.value.code == 0
    assert "kpfm-bem" in capsys.readouterr().out


def test_init_and_check(tmp_path, capsys):
    assert main(["init", str(tmp_path)]) == 0
    assert (tmp_path/"CONFIG_BASIC.py").exists() and (tmp_path/"CONFIG_ADVANCED.py").exists()
    assert main(["check", str(tmp_path/"CONFIG_BASIC.py")]) == 0


def test_options(capsys):
    assert main(["options", "KAPPA"]) == 0
    assert "PIXEL_KAPPA" in capsys.readouterr().out


def test_configuration_error(tmp_path, capsys):
    p = tmp_path/"CONFIG.py"
    p.write_text("GAP_MN = 5.0\n")
    assert main(["check", str(p)]) == 2
    assert "did you mean GAP_NM" in capsys.readouterr().err


def test_unknown_validation(capsys):
    assert main(["validate", "nothing"]) == 2


def test_clean_deletes_only_regenerable_files(tmp_path):
    """clean removes checkpoints and flat caches (and run folders with --outputs), nothing else."""
    cache = tmp_path/"cache"; cache.mkdir()
    (cache/"flat_AM_FM_x.npz").write_bytes(b"0"); (cache/"notes.txt").write_text("keep")
    run = tmp_path/"outputs"/"image"; (run/"checkpoints").mkdir(parents=True)
    (run/"checkpoints"/"point_000000.npz").write_bytes(b"0"); (run/"image.npz").write_bytes(b"0")
    (run/"run_summary.json").write_text("{}")
    other = tmp_path/"outputs"/"mine"; other.mkdir(); (other/"data.npz").write_bytes(b"0")
    cfg = tmp_path/"CONFIG.py"; cfg.write_text(f"FLAT_CACHE_DIR = {str(cache)!r}\n")
    assert main(["clean", str(cfg), "--checkpoints", "--caches", "--yes"]) == 0
    assert not (run/"checkpoints").exists() and not (cache/"flat_AM_FM_x.npz").exists()
    assert (cache/"notes.txt").exists() and (run/"image.npz").exists() and (other/"data.npz").exists()
    assert main(["clean", str(cfg), "--outputs", "--yes"]) == 0
    assert not run.exists() and (other/"data.npz").exists()


@pytest.mark.parametrize("save_csv", [False, True])
def test_csv_only_with_save_csv(tmp_path, save_csv):
    """image.npz is always written; image_long.csv only with SAVE_CSV = True."""
    p = tmp_path/"CONFIG.py"
    p.write_text(f"SOLUTION_METHOD = 'zero_order_fft'\nIMAGE_NX = 3\nIMAGE_NY = 3\nSAVE_PNG = False\n"
                 f"SAVE_CSV = {save_csv}\nOUTPUT_DIR = {str(tmp_path/'out')!r}\n")
    assert main(["image", str(p)]) == 0
    run = next((tmp_path/"out").iterdir())
    assert (run/"image.npz").exists()
    assert (run/"image_long.csv").exists() == save_csv
    assert not (run/"checkpoints").exists()             # deleted at the end of the run
