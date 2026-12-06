"""Feedback item #9 follow-up (Wouter 13-10: loss-based thresholds become the main rule).

The cut-off for the first test year is chosen on the predictions for the year before it, from an extra
"calibration" window (ews_common.calibration_split). The main run fits that window but does not store its
predictions, so the loss rule could not be applied to the first test year. This script refits ONLY the
calibration window, with the frozen code of one seed worktree, and stores its predictions.

Nothing in the worktree is written: the notebook's setup cells are executed in memory (every code cell before
the training cell; cells that save files are refused), then run_expanding_window is called on the calibration
split alone, for the baseline_t1 variant. Reproduction check: the F1 cut-off on the refitted predictions must
equal the stored best_threshold of the first test year (threshold_from_year = calibration year).

Usage: python fb04_v2.py <repo> <nb> <seed> <out_dir>

v2 copy (06-12-2026): out_dir must lie inside the v2 output folder (v2paths.OUT) and the pickle is written
through v2paths.out(). The v2 notebooks (commit 94d2761 saves test identifiers next to stored predictions) were
checked: in 11a-d the training cell is still the single cell containing run_expanding_window( and no cell before it
writes a file, so the in-memory execution, the save-cell refusal and the reproduction check are unchanged. The
final line also prints the elapsed seconds. Computation unchanged.
"""
import contextlib, io, json, os, pickle, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v2paths  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
import matplotlib
matplotlib.use("Agg")  # the setup cells may plot; never open a window
import numpy as np
import pandas as pd

repo, nb, seed = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
out_dir = Path(sys.argv[4]).resolve()  # resolve before chdir
_root = Path(v2paths.OUT).resolve()
assert out_dir == _root or _root in out_dir.parents, f"out_dir {out_dir} is outside {_root}"
_t0 = time.time()
nb_dir = repo / "notebooks"
os.chdir(nb_dir)                  # the notebooks read data with ../ paths
sys.path.insert(0, str(nb_dir))   # import THIS worktree's ews_common (the seed lives there)

nb_file = next(nb_dir.glob(f"{nb}_*.ipynb"))
cells = [c for c in json.load(open(nb_file, encoding="utf-8"))["cells"] if c["cell_type"] == "code"]
train_idx = next(i for i, c in enumerate(cells) if "run_expanding_window(" in "".join(c["source"]))
WRITES = ("to_excel", "to_parquet", "to_csv", "pickle.dump", "savefig")

ns = {}
log = io.StringIO()
with contextlib.redirect_stdout(log):
    for c in cells[:train_idx]:
        src = "".join(c["source"])
        assert not any(w in src for w in WRITES), f"setup cell writes a file:\n{src[:200]}"
        exec(src, ns)

from ews_common import run_expanding_window, f1_optimal_threshold

cal_train, cal_test = ns["calibration"]
cal_year = int(cal_test["year"].values[0])
with contextlib.redirect_stdout(log):
    _, params, proba, _ = run_expanding_window(
        [ns["calibration"]], ns["feature_sets"], ns["feature_sets_lr"], [("baseline_t1", False)],
        target=ns["target"], country_col=ns["country_col"], n_trials=ns.get("N_TRIALS", 50),
        calibration=None,
    )

# Reproduction check against the stored results of the first test year
res = pd.read_excel(repo / f"outputs/results/{nb}/results_{nb}_final.xlsx", sheet_name="all_results")
res = res[(res.variant == "baseline_t1") & (res.threshold_from_year == cal_year)]
diffs = []
for (mdl, ds, yr, var), (y, p) in proba.items():
    if ds not in ("micro", "macro", "integrated"):
        continue
    stored = res[(res.model == mdl) & (res.dataset == ds)]["best_threshold"]
    assert len(stored) == 1, (mdl, ds, len(stored))
    diffs.append(abs(f1_optimal_threshold(y, p) - float(stored.iloc[0])))

payload = dict(seed=seed, nb=nb, cal_year=cal_year,
               train_years=(int(cal_train.year.min()), int(cal_train.year.max())),
               proba_store=proba, best_params=params)
with open(v2paths.out(*out_dir.relative_to(_root).parts, f"calib_{nb}_seed{seed}.pkl"), "wb") as fh:
    pickle.dump(payload, fh)
print(f"seed {seed} {nb}: calibration year {cal_year}, {len(diffs)} fits, "
      f"max |F1 threshold - stored| = {max(diffs):.2e}, tuned fits = {sum(bool(v) for v in params.values())}, "
      f"{time.time() - _t0:.0f}s")
