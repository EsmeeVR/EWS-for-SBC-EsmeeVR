# Rerun v2 (branch `final-v2`, seed 42)

This rerun fixes four errors found after the final run of September 2026 (`final-2026-09`) and runs the
whole pipeline once with seed 42. It follows the design in
`docs/superpowers/specs/2026-12-01-rerun-v2-design.md` and the reading rule agreed on 18-09-2026 (see
[RERUN.md](RERUN.md), "Pre-registered reading"). The scope is errors only. Design questions stay with
the supervisors.

## What was fixed, per commit

| Commit | Audit ID | What changed |
|---|---|---|
| `1eff4ec` | A60 (new; the commit message says A59) | `panel_impute` wrote imputed values back to the wrong rows after sorting. Observed values now stay on their own rows; NB01 asserts that every observed cell is unchanged after imputation, in both sets. |
| `4133b1e` | A8 | Bank panel: within-bank forward fill, then the within-year median. No interpolation and no within-bank mean, so no later value of the same bank is used. Macro (NB02 `interpolate_levels`): within-country forward fill. |
| `09d967a` | A20 | Imputed ratio cells that are missing because the data are missing are rebuilt from the bank's own level components (narrow form, spec 4.3). Cells removed by a domain bound are never rebuilt; a rebuilt value must pass the same bound. |
| `d024861`, `7aa19ef` | A2, A17 | Entity screen under the EU credit-institution rule (spec 4.4): `data/micro/entity_screen.csv`, 47 actions on a closed list, each with a reason and a source. NB16 applies the year-specific drops, so the descriptives describe the modelling sample. |

Output-only commits in the same run: `94d2761` (bank id, year and country saved next to every stored
prediction in `outputs/results/<spec>/test_ids.parquet`; not committed, because it is bank level),
`ae51d92` and `8e100ea` (`tools/economic_attribution.py`, E1 to E5).

### Entity screen counts

| | Before | After |
|---|---|---|
| Actions in `entity_screen.csv` | | 42 whole-entity drops, 5 year-specific drops |
| Clean base panel, banks | 497 | 455 |
| Clean base panel, bank-years | 4,405 | 4,187 |
| Lag-1 modelling panel, banks | 474 | 436 |
| Lag-1 modelling panel, rows | 3,873 | 3,683 |
| Descriptives sample (NB16), bank-years | | 4,169 |

### A20 rebuild report

From `outputs/tables/a20_rebuild_report.csv` (cells per ratio and set):

| Set | Ratio | Rebuilt | Kept on forward fill / median | Left out, domain bound | Left out, source |
|---|---|---|---|---|---|
| baseline | c_leverage | 1 | 0 | 22 | 0 |
| baseline | r_cti | 1 | 0 | 0 | 21 |
| baseline | r_dep_liab | 13 | 27 | 0 | 0 |
| baseline | r_loans_assets | 10 | 2 | 0 | 0 |
| robustness | c_eqratio | 1 | 0 | 10 | 0 |
| robustness | c_leverage | 1 | 0 | 22 | 0 |
| robustness | r_cti | 1 | 0 | 0 | 21 |
| robustness | r_dep_liab | 13 | 27 | 0 | 0 |
| robustness | r_loans_assets | 10 | 2 | 0 | 0 |
| robustness | r_loans_dep | 11 | 31 | 144 | 1 |
| robustness | p_nim | no component pair | | | |

In `r_loans_dep`, 4 rebuilt values failed the bound and fell back to the forward fill or median.

### Macro data

The A8 macro change moves two series only: `RXF11FX_REVS` and `fx_g` for Luxembourg in 1998 to 2001
(1998-1999 in the clean macro file, 1999-2001 in the lagged country-level merges). These years lie
before the bank sample (2004 onwards), so 11a-11d, whose macro data start in 2004, are unaffected.
They do lie inside the training data of 12b, whose extended macro panel starts in 1995. In 12b, 58 of
84 cells changed (17 with a change in AUROC beyond float noise, from -0.083 to +0.140, for example XGBoost 2010 +0.140;
configuration means +0.001 for macro_standalone and -0.004 for rt1). These 12b deltas are attributed
to A8 (macro). The cells of 12a (60), 12a_gran (30) and 12b_gran (30) are identical to the old run,
which also shows that the pipeline is deterministic for unchanged inputs.

## How it was run

```bash
py -3.12 -m pytest -q                                          # 36 passed
py -3.12 tools/run_pipeline.py                                 # 01 -> 16, rt2, rr_panels, R&R
py -3.12 tools/compare_runs.py --old final-2026-09 --label v2-seed42
py -3.12 tools/economic_attribution.py --run . --out outputs/economic
```

## Comparison with `final-2026-09`

Full report: `outputs/compare/v2-seed42/report.md` (cell level in `cells.csv`). On the pipeline's own
windows: 594 cells compared, 146 identical (all macro-only: 12a, 12a_gran and 12b_gran in full, 26 of 84 cells in 12b), 448 changed; 34 claim changes
and 14 configuration means that moved by 0.01 or more. That report uses 2010-2012 for 11a and 11b
baseline_t1, the window of the old run.

The paper's claims use the test years **2011-2012** at both lags. The table below is computed from the
`all_results` sheets of both runs (`outputs/results/<spec>/results_<spec>_final.xlsx`): mean AUROC over
the six models (lr_no_dummies left out), at two decimals. Relative change is computed on the
two-decimal values, as the rule prescribes. For 11c, 11d and every rt1 row this equals the pipeline's
own window; only 11a and 11b baseline_t1 differ.

| Spec | Variant | Configuration | Old | New | Relative change | Reading |
|---|---|---|---|---|---|---|
| 11a | baseline_t1 | micro | 0.85 | 0.83 | -2.4% | not small |
| 11a | baseline_t1 | macro | 0.73 | 0.77 | +5.5% | not small |
| 11a | baseline_t1 | integrated | 0.78 | 0.73 | -6.4% | not small |
| 11a | rt1 | micro | 0.87 | 0.87 | 0.0% | same |
| 11a | rt1 | macro | 0.88 | 0.86 | -2.3% | not small |
| 11a | rt1 | integrated | 0.88 | 0.88 | 0.0% | same |
| 11b | baseline_t1 | micro | 0.81 | 0.83 | +2.5% | not small |
| 11b | baseline_t1 | macro | 0.86 | 0.86 | 0.0% | same |
| 11b | baseline_t1 | integrated | 0.87 | 0.86 | -1.1% | small, flagged |
| 11b | rt1 | micro | 0.88 | 0.89 | +1.1% | small, flagged |
| 11b | rt1 | macro | 0.87 | 0.87 | 0.0% | same |
| 11b | rt1 | integrated | 0.90 | 0.88 | -2.2% | not small |
| 11c | baseline_t1 | micro | 0.75 | 0.84 | +12.0% | not small |
| 11c | baseline_t1 | macro | 0.66 | 0.70 | +6.1% | not small |
| 11c | baseline_t1 | integrated | 0.69 | 0.70 | +1.4% | small, flagged |
| 11c | rt1 | micro | 0.84 | 0.89 | +6.0% | not small |
| 11c | rt1 | macro | 0.85 | 0.86 | +1.2% | small, flagged |
| 11c | rt1 | integrated | 0.87 | 0.87 | 0.0% | same |
| 11d | baseline_t1 | micro | 0.74 | 0.83 | +12.2% | not small |
| 11d | baseline_t1 | macro | 0.76 | 0.78 | +2.6% | not small |
| 11d | baseline_t1 | integrated | 0.75 | 0.76 | +1.3% | small, flagged |
| 11d | rt1 | micro | 0.84 | 0.87 | +3.6% | not small |
| 11d | rt1 | macro | 0.86 | 0.86 | 0.0% | same |
| 11d | rt1 | integrated | 0.88 | 0.88 | 0.0% | same |

Count: 7 of 24 means are the same at two decimals, 5 are small (flagged), 12 are not small.

### Reading under the 18-09-2026 rule

- Rules 1 and 2: the five small changes above are flagged, so that the reported numbers can be updated.
- Rule 3: 17 of 24 configuration means move, and every bank-level spec has at least one change that is
  not small. The fixed version is the one to use.
- Rule 4: the claim changes and their attribution follow below.

### Claim changes, 2011-2012 (six models)

| Spec, variant | Order of configurations (old to new) | Integrated beats both | Best configuration per model that changed |
|---|---|---|---|
| 11a baseline_t1 | micro > integrated > macro to micro > macro > integrated | 1/6 to 0/6 | decision tree: integrated to micro (micro best 4/6 to 5/6) |
| 11a rt1 | integrated > macro > micro to integrated > micro > macro | 3/6 to 3/6 | LightGBM: macro to micro |
| 11b baseline_t1 | integrated > macro > micro (unchanged) | 4/6 to 3/6 | LightGBM: integrated to macro; MLP: integrated to macro; XGBoost: macro to integrated |
| 11b rt1 | integrated > micro > macro to micro > integrated > macro | 3/6 to 4/6 | XGBoost: macro to integrated |
| 11c baseline_t1 | micro > integrated > macro (unchanged) | 1/6 to 0/6 | random forest: integrated to micro (micro best 5/6 to 6/6) |
| 11c rt1 | integrated > macro > micro to micro > integrated > macro | 4/6 to 1/6 | LightGBM, random forest, XGBoost: integrated to micro |
| 11d baseline_t1 | macro > integrated > micro to micro > macro > integrated | 1/6 to 1/6 (decision tree, then random forest) | decision tree: integrated to micro; MLP: macro to micro; random forest: macro to integrated; XGBoost: macro to micro |
| 11d rt1 | integrated > macro > micro to integrated > micro > macro | 3/6 to 2/6 | XGBoost: integrated to macro |

Note: compare_runs also lists "logistic_regression micro to macro" for 11d rt1. It comes from a 1.000/1.000 tie in the old run (macro and micro both 1.000 on 2011-2012), a tie-break artefact.

The pipeline-window report also lists claim changes for rt2a and rt2b (pre-crisis relabelling, test
year 2007); see `outputs/compare/v2-seed42/report.md`.

### Attribution to the fixes

- **Macro configuration** (macro features only, on bank-year rows). A60, A8 (bank) and A20 change only
  bank-level variables, and the A8 macro change lies outside the bank sample (see Macro data; it does move 12b). The only fix
  that changes what the macro configuration sees is the **entity screen** (A2/A17), through the rows:
  which banks, and so how many bank-years per country-year, enter training and test. The imputation
  fixes fill values and do not change the row count. By logic, the macro shifts in 11a baseline
  (+5.5%), 11a rt1 (-2.3%), 11c baseline (+6.1%) and 11d baseline (+2.6%), and the flagged small macro
  shift in 11c rt1, come from the entity screen, including the re-tuned hyperparameters that follow
  from the changed rows.
- **Micro and integrated configurations.** All four fixes touch the bank-level inputs (A60, A8 bank,
  A20 and the entity screen), in both indicator sets. No single fix can be named by logic. Every claim
  change above involves the micro or the integrated mean, so each of them could come from any of the
  four fixes, alone or together. Naming the responsible fix needs staged reruns of the fix commits
  (`1eff4ec`, then `4133b1e`, then `09d967a`, then `d024861` with `7aa19ef`). These were not run.
- **rt2a / rt2b.** Bank-level panels as well; the same four candidates.

## Economic analyses (E1 to E5)

Descriptive, not pre-registered. Tables only; the reading is for the session with Esmée. All files
are in `outputs/economic/` (definitions in `README.txt` there), one file per analysis and spec (11a,
11b, 11c, 11d), variant baseline_t1, test years 2011-2012, micro and integrated:

| Analysis | Files |
|---|---|
| E1 indicator directions | `e1_directions_<spec>.csv` |
| E2 per-country profiles | `e2_country_profiles_<spec>.csv` |
| E3 false alarms (alpha 0.7, 0.8, 0.9) | `e3_false_alarm_counts_<spec>.csv`, `e3_false_alarm_profiles_<spec>.csv`, `e3_thresholds_<spec>.csv` |
| E4 West vs CEE | `e4_west_cee_<spec>.csv` |
| E5 euro vs non-euro | `e5_euro_<spec>.csv`, `e5_overlap_<spec>.csv` |

For lag 2 (11c, 11d), E3 covers 2012 only, because 2011 has no stored predecessor year for the
threshold.

## R&R (crisis-definition check), seed 42

The first attempt of rr11a_RR stopped after 1,037 minutes with an interrupted MLP fit (most likely the
machine slept and the 6-hour per-cell wall-clock timeout fired). Re-run with `--from rr11a_RR` on
02-12-2026: all four notebooks completed in 0.59 h (log `outputs/run_logs/v2_seed42_rr_resume.log`).

Mean AUROC over the six models (lr_no_dummies left out), matched sample; R&R labels on 2010-2014,
L&V labels on the same rows 2010-2012. The old values reproduce the 15-11 R&R report.

| Set | Labels | Old (mi / ma / in) | New (mi / ma / in) | Order old | Order new |
|---|---|---|---|---|---|
| Baseline (11a) | R&R | 0.800 / 0.760 / 0.773 | 0.806 / 0.755 / 0.752 | mi > in > ma | mi > ma > in |
| Baseline (11a) | L&V | 0.726 / 0.676 / 0.704 | 0.712 / 0.700 / 0.685 | mi > in > ma | mi > ma > in |
| Extended (11b) | R&R | 0.788 / 0.786 / 0.800 | 0.807 / 0.793 / 0.816 | in > mi > ma | in > mi > ma |
| Extended (11b) | L&V | 0.692 / 0.742 / 0.709 | 0.710 / 0.702 / 0.705 | ma > in > mi | mi > in > ma |

In the baseline set micro ranks first under both definitions in seed 42, as before. Which fix drives
the changes needs the staged reruns (same four candidates as above).

## Next

Per spec section 6, Esmée decides on the four other seeds, R&R, pre-onset LOCO, equal weights, the
feedback-oct 2011-2012 scripts (fb09 to fb22), paper text and a note to Wouter.
