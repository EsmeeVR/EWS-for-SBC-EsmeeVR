import re
from pathlib import Path

import pytest

from paper_v2 import v2paths

PKG = Path(__file__).resolve().parents[1] / "tools" / "paper_v2"


def test_seeds_exactly_five_and_exist():
    assert set(v2paths.SEEDS) == {42, 7, 13, 27, 99}
    for seed, p in v2paths.SEEDS.items():
        assert p.is_dir(), (seed, p)
    assert v2paths.MAIN == v2paths.SEEDS[42]


def test_out_inside_out_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(v2paths, "OUT", tmp_path / "v2")
    p = v2paths.out("fb08", "x.xlsx")
    assert p == tmp_path / "v2" / "fb08" / "x.xlsx"
    assert p.parent.is_dir()


def test_out_refuses_escape(tmp_path, monkeypatch):
    monkeypatch.setattr(v2paths, "OUT", tmp_path / "v2")
    with pytest.raises(ValueError):
        v2paths.out("..", "old.csv")
    with pytest.raises(ValueError):
        v2paths.out("fb08", "..", "..", "old.csv")


WRITERS = re.compile(r"\.to_excel\(|\.to_csv\(|ExcelWriter\(|\.write_text\(|open\([^)]*,\s*[\"']w")
# to_excel on an already-open ExcelWriter (xl / w) is fine: the writer itself was built from out(
OK = re.compile(r"out\(|\.to_excel\((xl|w)\b")


def test_static_guard_no_old_repo_and_no_writes_outside_out():
    files = sorted(PKG.glob("*.py"))
    assert files
    for f in files:
        for n, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            assert "thesis-ews-final" not in line, f"{f.name}:{n} reads an old repo"
            if f.name == "v2paths.py":
                continue
            if WRITERS.search(line):
                assert OK.search(line), f"{f.name}:{n} writes outside out(): {line.strip()}"


def test_loss_chain_files_exist_and_compile():
    for name in ["fb03", "fb04", "fb05", "fb06", "fb07", "fb15"]:
        f = PKG / f"{name}_v2.py"
        assert f.is_file(), f
        compile(f.read_text(encoding="utf-8"), str(f), "exec")
    assert (PKG / "fb04_run_all_v2.py").is_file()


def test_fb15_v2_does_not_edit_paper_files():
    src = (PKG / "fb15_v2.py").read_text(encoding="utf-8")
    # code only: the docstring mentions what was dropped
    code = src.split('"""', 2)[2]
    for bad in ("shutil", ".tex", "copy2", "Terugkoppeling", "old/"):
        assert bad not in code, bad


def test_fb04_v2_refuses_out_dir_outside_v2(tmp_path):
    import subprocess, sys
    r = subprocess.run([sys.executable, str(PKG / "fb04_v2.py"), str(v2paths.MAIN), "11a", "42", str(tmp_path)],
                       capture_output=True, text=True)
    assert r.returncode != 0 and "outside" in r.stderr
