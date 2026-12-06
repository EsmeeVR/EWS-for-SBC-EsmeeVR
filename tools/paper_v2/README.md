# paper_v2: v2 downstream analyses

Re-runs of the feedback-round (15-11-2026) analyses on the v2 five-seed trees (seed 42 = `thesis-ews-v2`, seeds 7/13/27/99 =
`thesis-ews-v2-s<N>`). Paths come from `v2paths.py`; every script reads the v2 trees and the read-only feedback folder
(`...\Paper IJF\feedback-oct`) and writes only below `feedback-oct\outputs\v2\` (via `v2paths.out()`), except the equal-weighting
and LOCO runs, which write inside the trees as their tools do.

## Scripts

| Script | Reproduces | Inputs | Output (under `outputs/v2/` unless noted) |
|---|---|---|---|
| `fb02_v2` | feedback check fb02 | v2 trees | see script docstring |
| `fb08_v2` | fb08 | v2 trees | see script docstring |
| `fb19_v2` | fb19 | v2 trees | see script docstring |
| `fb21_v2 <2011-12 or 2010-12>` | indicator check on a test-year window | v2 trees, panel | see script docstring |
| `fb23_v2` | fb23 | v2 trees | see script docstring |
| `fb04_run_all_v2` (calls `fb04_v2`) | calibration-window refit of 11a-d, 5 seeds x 4 = 20 fits | v2 trees | `calib/calib_<nb>_seed<N>.pkl`; per-fit stderr in `logs/fb04/` |
| `fb03_v2`, `fb05_v2`, `fb06_v2`, `fb07_v2` | loss-rule chain (needs the calibration pickles) | `calib/`, v2 trees | see script docstrings (fb06 writes `window2011/`) |
| `fb15_v2` | granularity claims 5.2 / supplement (PASS/FAIL lines) | `window2011/`, `fb06_window_2011.xlsx` | `fb15_granularity_claims.txt` |
| `eqw_run_all` | equal country-year weighting check, 5 seeds x 11a/11b x eqw 0/1, then `tools/eqw_score.py` | v2 tree 42 (all seeds via `EWS_SEED`) | `outputs/eqweight/` inside the tree 42 |
| `tools/precrisis_loco.py` + `tools/precrisis_evaluate.py` | pre-crisis leave-one-country-out and its evaluation | each seed tree | `outputs/precrisis/` inside each tree |

## Pre-crisis folders

The five trees contain tracked copies of the OLD pre-crisis results in `outputs/precrisis/`. The LOCO tool resumes by
skipping existing fold files, so the runner first moves `outputs/precrisis` to `outputs/precrisis_pre_v2` in each tree
(only when `precrisis_pre_v2` does not exist; if both exist, `precrisis` is v2 work and stays). Nothing is deleted. Git then
shows the old files as moved or deleted; that is expected. The runner never stages or commits.

## Running everything

    py -3.12 tools/paper_v2/run_all.py            # all groups
    py -3.12 tools/paper_v2/run_all.py --only cheap chain
    py -3.12 tools/paper_v2/run_all.py --dry-run  # prints commands and move plan, runs and moves nothing

Order: `cheap` (fb02, fb08, fb19, fb21 x2, fb23), `chain` (fb04_run_all, fb03, fb05, fb06, fb07, fb15; stops at the first
failure), `eqw`, `loco` (move-aside, LOCO seeds 42, 7, 13, 27, 99 at lag 1, evaluation). A failed step is logged and the
run goes on (the evaluation is skipped if a LOCO run failed). Progress: `C:\Users\esmvr\v2_downstream.log`
(`[dd-mm HH:MM] START/DONE/FAILED <step>`, last line `ALL DONE`); each step's output is appended to
`feedback-oct\outputs\v2\logs\<step>.log` under a `===== run start` header (a restart keeps the earlier logs). Windows
is kept awake while it runs.

## Runtimes

Measured on the 06-12-2026 run (one laptop): the cheap scripts take minutes each. The fb04 chain takes about 5 minutes
in total, including the 20 refits of fb04_run_all (about 6 s each). The eqw group is 20 runs of about 6-7 minutes each,
about 2 hours. LOCO takes about 1.5 hours per seed, about 7.5 hours for the five seeds; the evaluation about 3 minutes.
