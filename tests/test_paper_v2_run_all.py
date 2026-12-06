import subprocess
import sys
from pathlib import Path

from paper_v2 import run_all

SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "paper_v2" / "run_all.py"


def _tree(tmp_path, name, with_pre=False):
    t = tmp_path / name
    (t / "outputs" / "precrisis" / "lag1").mkdir(parents=True)
    (t / "outputs" / "precrisis" / "lag1" / "fold_AUT.parquet").write_text("x")
    if with_pre:
        (t / "outputs" / "precrisis_pre_v2").mkdir()
    return t


def test_move_aside_moves_when_pre_v2_absent(tmp_path):
    t = _tree(tmp_path, "a")
    run_all.move_precrisis_aside([t])
    assert not (t / "outputs" / "precrisis").exists()
    assert (t / "outputs" / "precrisis_pre_v2" / "lag1" / "fold_AUT.parquet").read_text() == "x"


def test_move_aside_leaves_precrisis_when_both_exist(tmp_path):
    t = _tree(tmp_path, "b", with_pre=True)
    run_all.move_precrisis_aside([t])
    assert (t / "outputs" / "precrisis" / "lag1" / "fold_AUT.parquet").exists()
    assert list((t / "outputs" / "precrisis_pre_v2").iterdir()) == []


def test_move_aside_dry_run_moves_nothing(tmp_path):
    t = _tree(tmp_path, "c")
    msgs = run_all.move_precrisis_aside([t], dry_run=True)
    assert (t / "outputs" / "precrisis").exists() and not (t / "outputs" / "precrisis_pre_v2").exists()
    assert "would move" in msgs[0]


def test_dry_run_touches_nothing():
    log = run_all.LOG
    log_before = log.stat().st_mtime if log.exists() else None
    logs_dir = run_all.v2paths.OUT / "logs"
    n_before = len(list(logs_dir.rglob("*"))) if logs_dir.exists() else 0
    pre = [t / "outputs" / "precrisis_pre_v2" for t in run_all.v2paths.SEEDS.values()]
    pre_before = [p.exists() for p in pre]
    r = subprocess.run([sys.executable, str(SCRIPT), "--dry-run"], capture_output=True, text=True, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    assert "ALL DONE" in r.stdout and r.stdout.count("DRY ") == 19
    assert (log.stat().st_mtime if log.exists() else None) == log_before
    assert (len(list(logs_dir.rglob("*"))) if logs_dir.exists() else 0) == n_before
    assert [p.exists() for p in pre] == pre_before
