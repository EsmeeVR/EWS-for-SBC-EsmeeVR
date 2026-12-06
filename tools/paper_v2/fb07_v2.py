"""Open checks left after fb06 (see 10_window_2011_claim_check.md, "Not done in this run"), on both windows so the
result is ready whichever window Wouter picks (2011-2012 for both lags, or 2010-2012 for lag 1).
Read-only on the five seed worktrees; nothing is refitted.

  1. Per-model bootstrap significance (5.1 Holm sentence): the per-model, per-test-year country-cluster bootstrap
     p-values are stored in results_{nb}_final.xlsx, sheet delong_raw (column p_boot, from
     ews_common.add_cluster_bootstrap). Holm is redone within each comparison across models x the test years of
     the window, as in the pipeline (which used all test years 2010-2012).
  2. Per-model loss as alpha rises (appendix_loss caption: "loss falls for every model as alpha rises"), from
     outputs/window2011/B_thresholds_per_model.csv (fb06).
  3. Country-level macro model vs bank-level macro scored per country-year, with and without LR, per seed
     (5.3 granularity: the sign of the gap without LR).

Output: feedback-oct/outputs/v2/fb07/fb07_open_checks.xlsx + fb07_open_checks.txt

v2 copy (06-12-2026): reads the v2 seed trees (holm_adjust from the v2 seed-42 notebooks) and
outputs/v2/window2011/ (fb06_v2); writes under outputs/v2/fb07/. Computation unchanged.
"""
import pickle
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v2paths  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(v2paths.MAIN / "notebooks"))
from ews_common import holm_adjust  # noqa: E402

SEEDS = v2paths.SEEDS
SPECS = {"base_l1": "11a", "ext_l1": "11b", "base_l2": "11c", "ext_l2": "11d"}
GRAN = {"base_l1": "12a_gran", "ext_l1": "12b_gran"}
MODELS = ["logistic_regression", "decision_tree", "random_forest", "xgboost", "lightgbm", "mlp"]
WINDOWS = {"2011-12": [2011, 2012], "2010-12": [2010, 2011, 2012]}
lines = []


def say(*a):
    lines.append(" ".join(str(x) for x in a))


def auc(y, s):
    y = np.asarray(y)
    return roc_auc_score(y, s) if 0 < y.sum() < len(y) else np.nan


def seed_range(s):
    return f"{s.min():.3f}-{s.max():.3f}"


# ============================ 1. per-model bootstrap + Holm ============================
dl = []
for seed, repo in SEEDS.items():
    for spec, nb in SPECS.items():
        d = pd.read_excel(repo / f"outputs/results/{nb}/results_{nb}_final.xlsx", sheet_name="delong_raw")
        d = d[(d.variant == "baseline_t1") & d.comparison.str.startswith("integrated_vs_")].copy()
        d["seed"], d["spec"] = seed, spec
        dl.append(d)
dl = pd.concat(dl, ignore_index=True)

say("=" * 100)
say("1. PER-MODEL COUNTRY-CLUSTER BOOTSTRAP (bank-year, per test year), Holm within comparison across models x years")
say("=" * 100)
rows = []
for wname, yrs in WINDOWS.items():
    for (seed, spec, comp), g in dl[dl.test_year.isin(yrs)].groupby(["seed", "spec", "comparison"]):
        if g.test_year.nunique() != len(yrs):
            continue  # lag 2 has no 2010
        g = g.copy()
        g["p_holm_window"] = holm_adjust(g.p_boot.to_numpy())
        g["window"] = wname
        rows.append(g)
boot = pd.concat(rows, ignore_index=True)
boot["sig_pos"] = (boot.p_boot < 0.05) & (boot.diff_auroc > 0)
boot["sig_neg"] = (boot.p_boot < 0.05) & (boot.diff_auroc < 0)
boot["sig_holm"] = boot.p_holm_window < 0.05
for wname in WINDOWS:
    for spec in SPECS:
        b = boot[(boot.window == wname) & (boot.spec == spec)]
        if b.empty:
            continue
        say(f"\n[{wname}] {spec}")
        for comp, g in b.groupby("comparison"):
            # per model: number of test years with a significant difference (uncorrected), by seed
            pos = g.groupby(["model", "seed"]).sig_pos.sum().unstack("seed")
            neg = g.groupby(["model", "seed"]).sig_neg.sum().unstack("seed")
            holm = g.groupby("seed").sig_holm.sum()
            say(f"  {comp}: significant after Holm per seed {holm.to_dict()}")
            for m in MODELS:
                if m in pos.index:
                    say(f"    {m:20s} years sig. integrated higher {pos.loc[m].to_dict()} | lower {neg.loc[m].to_dict()}")

# ============================ 2. per-model loss as alpha rises ============================
say("\n" + "=" * 100)
say("2. PER-MODEL LOSS UNDER THE LOSS RULE AS ALPHA RISES (mean over the test years of the window)")
say("=" * 100)
B = pd.read_csv(v2paths.out("window2011", "B_thresholds_per_model.csv"))
B = B[B.model.isin(MODELS)]
L = B.pivot_table(index=["window", "spec", "seed", "model", "config"], columns="alpha", values="L")
L["falls_78"] = L[0.8] < L[0.7]
L["falls_89"] = L[0.9] < L[0.8]
L["falls_both"] = L.falls_78 & L.falls_89
for wname in WINDOWS:
    for spec in SPECS:
        try:
            d = L.loc[(wname, spec)]
        except KeyError:
            continue
        n = len(d)
        say(f"[{wname}] {spec}: falls 0.7->0.8 in {d.falls_78.sum()}/{n} fits, 0.8->0.9 in {d.falls_89.sum()}/{n}, "
            f"both in {d.falls_both.sum()}/{n}")
        bad = d[~d.falls_both].reset_index()
        for _, r in bad.iterrows():
            say(f"    not falling: seed {r.seed} {r.model} {r.config}: L0.7 {r[0.7]:.3f} L0.8 {r[0.8]:.3f} L0.9 {r[0.9]:.3f}")

# ============================ 3. country model vs bank-level macro, per seed ============================
say("\n" + "=" * 100)
say("3. COUNTRY-LEVEL MACRO MODEL vs BANK-LEVEL MACRO SCORED PER COUNTRY-YEAR (per seed)")
say("=" * 100)
C = pd.read_csv(v2paths.out("window2011", "C_countryyear_per_model_year.csv"))
cm_rows = []
for seed, repo in SEEDS.items():
    for spec, gran in GRAN.items():
        gs = pickle.load(open(repo / f"outputs/results/{gran}/proba_store_final.pkl", "rb"))
        for (mdl, cfg, yr, var), (y, p) in gs.items():
            if var == "macro_standalone":  # the store also holds onset-excluded (rt1) fits
                cm_rows.append(dict(seed=seed, spec=spec, model=mdl, year=int(yr), auroc=auc(y, p)))
CM = pd.DataFrame(cm_rows)
res3 = []
for wname, yrs in WINDOWS.items():
    for spec in GRAN:
        for label, models in [("six", MODELS), ("noLR", MODELS[1:])]:
            cm = CM[(CM.spec == spec) & CM.year.isin(yrs) & CM.model.isin(models)].groupby("seed").auroc.mean()
            bl = C[(C.spec == spec) & C.year.isin(yrs) & C.model.isin(models)]
            bl = bl.groupby(["seed", "config"]).auroc.mean().unstack("config")
            gap = cm - bl["macro"]
            res3.append(pd.DataFrame(dict(window=wname, spec=spec, models=label, country_model=cm,
                                          bank_macro=bl["macro"], bank_integrated=bl["integrated"],
                                          bank_micro=bl["micro"], gap_vs_macro=gap)))
            say(f"[{wname}] {spec} {label:4s}: country model seed42 {cm.loc[42]:.3f} vs bank-level macro {bl.loc[42, 'macro']:.3f} "
                f"| gap per seed {gap.round(3).to_dict()} | country model below macro in {(gap < 0).sum()}/5, "
                f"below integrated {(cm < bl['integrated']).sum()}/5, below micro {(cm < bl['micro']).sum()}/5")
res3 = pd.concat(res3).reset_index().rename(columns={"index": "seed"})

with pd.ExcelWriter(v2paths.out("fb07", "fb07_open_checks.xlsx")) as xl:
    boot.to_excel(xl, sheet_name="1_bootstrap_per_model", index=False)
    L.reset_index().to_excel(xl, sheet_name="2_loss_by_alpha", index=False)
    res3.to_excel(xl, sheet_name="3_country_model", index=False)
v2paths.out("fb07", "fb07_open_checks.txt").write_text("\n".join(lines), encoding="utf8")
print("\n".join(lines))
