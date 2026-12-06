"""EWS_SEED=N in this tree reproduces the seed values of the v2 seed tree for seed N (no model fitting).

The seed trees (thesis-ews-v2-s<N>) differ from this tree by one commit that replaces 42 by N. The
equal-weighting check runs every seed from this tree via EWS_SEED, so it is only valid if that switch
covers every place the seed commit changed:
  * notebooks/ews_common.py: every random_state=, TPESampler(seed=) and bootstrap seed= default;
  * the notebook cells that tools/eqw_run.py reproduces (11a cells 1, 2, 16, 17, 24, 29, 39; 11b cells
    1, 2, 14, 15, 22, 27, 36) carry no seed, so they are identical in the seed tree;
  * the remaining seed changes in the seed tree's notebooks sit in diagnostic cells that eqw_run does
    not run (LR inspection, H3), which do not enter the per-country-year scoring.
"""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "paper_v2"))
import v2paths  # noqa: E402

SEED_TREES = {n: p for n, p in v2paths.SEEDS.items() if n != 42}
KV = re.compile(r"\b(random_state|seed)\s*=\s*([A-Za-z0-9_]+)")
NB_FILES = {"11a": "11a_modelling_baseline_lag1.ipynb", "11b": "11b_modelling_robust_lag1.ipynb"}
REPRODUCED = {"11a": [1, 2, 16, 17, 24, 29, 39], "11b": [1, 2, 14, 15, 22, 27, 36]}


def seed_pairs(text):
    """(keyword, value) of every seed assignment in code lines, in file order."""
    out = []
    for line in text.splitlines():
        code = line.split("#", 1)[0]
        out += KV.findall(code)
    return out


def cell_src(path, i):
    return "".join(json.loads(path.read_text(encoding="utf-8"))["cells"][i]["source"])


def test_this_tree_default_is_42():
    pairs = seed_pairs((ROOT / "notebooks/ews_common.py").read_text(encoding="utf-8"))
    assert pairs and all(v == "SEED" for _, v in pairs if v != "None"), pairs


@pytest.mark.parametrize("n", sorted(SEED_TREES))
def test_seed_values_equal_seed_tree(n):
    tree = SEED_TREES[n]
    if not tree.exists():
        pytest.skip(f"{tree} not present")
    mine = seed_pairs((ROOT / "notebooks/ews_common.py").read_text(encoding="utf-8"))
    theirs = seed_pairs((tree / "notebooks/ews_common.py").read_text(encoding="utf-8"))
    # every seed assignment in the seed tree is N, and this tree has the same assignments in the
    # same order, each controlled by SEED
    assert theirs and all(v == str(n) for _, v in theirs), theirs
    assert [k for k, _ in mine] == [k for k, _ in theirs]
    assert all(v == "SEED" for _, v in mine)
    # the live module under EWS_SEED=n takes the seed tree's value everywhere it is used
    code = ("import sys, inspect; sys.path.insert(0, r'%s'); import ews_common as ec; "
            "d1 = inspect.signature(ec.cluster_bootstrap_auroc_diff).parameters['seed'].default; "
            "d2 = inspect.signature(ec.add_cluster_bootstrap).parameters['seed'].default; "
            "print(ec.SEED, d1, d2, ec.EQUAL_CY_WEIGHT, ec.CLASS_WEIGHT)" % (ROOT / "notebooks"))
    env = {**os.environ, "EWS_SEED": str(n)}
    env.pop("EWS_EQW", None)
    res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True,
                         check=True)
    assert res.stdout.split() == [str(n), str(n), str(n), "False", "balanced"], res.stdout + res.stderr


@pytest.mark.parametrize("n", sorted(SEED_TREES))
@pytest.mark.parametrize("nb", sorted(NB_FILES))
def test_reproduced_notebook_cells_carry_no_seed_and_match(n, nb):
    tree = SEED_TREES[n]
    if not tree.exists():
        pytest.skip(f"{tree} not present")
    mine = ROOT / "notebooks" / NB_FILES[nb]
    theirs = tree / "notebooks" / NB_FILES[nb]
    for i in REPRODUCED[nb]:
        a, b = cell_src(mine, i), cell_src(theirs, i)
        assert a == b, f"{nb} cell {i} differs between this tree and the seed {n} tree"
        assert not KV.search(a), f"{nb} cell {i} sets a seed"


@pytest.mark.parametrize("n", sorted(SEED_TREES))
def test_other_seed_changes_are_outside_eqw_run(n):
    """Every notebook cell the seed tree changed in 11a/11b is a diagnostic cell eqw_run does not run."""
    tree = SEED_TREES[n]
    if not tree.exists():
        pytest.skip(f"{tree} not present")
    for nb in NB_FILES:
        mine = json.loads((ROOT / "notebooks" / NB_FILES[nb]).read_text(encoding="utf-8"))["cells"]
        theirs = json.loads((tree / "notebooks" / NB_FILES[nb]).read_text(encoding="utf-8"))["cells"]
        assert len(mine) == len(theirs)
        changed = [i for i, (x, y) in enumerate(zip(mine, theirs)) if x["source"] != y["source"]]
        assert changed and not set(changed) & set(REPRODUCED[nb]), (nb, changed)
