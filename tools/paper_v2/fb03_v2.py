"""Feedback item #9 (Wouter 4): thresholds are chosen by F1 but the paper reports the asymmetric loss
L_alpha = alpha*MR + (1-alpha)*FAR. Sensitivity: choose the threshold for year t by minimising L_alpha on the
predictions for t-1 (same out-of-sample rule as the main run, A1), and compare the realised loss in t with the
F1 rule. Read-only on the five seed repos; uses the stored predictions only, no refit.

Scope: the 2009 calibration predictions that set the 2010 threshold are not stored, so the comparison covers
test years 2011-2012 for both rules (the F1 rule is recomputed on the same years, and its threshold is checked
against the stored best_threshold). Bank-year level, as in the paper's loss tables. Benchmarks without a
model: always alarm (L = 1-alpha) and never alarm (L = alpha); usefulness = min(alpha, 1-alpha) - L.

v2 copy (06-12-2026): reads the v2 seed trees (v2paths.SEEDS), writes outputs/v2/fb03_loss_thresholds.xlsx/.txt.
Computation unchanged.
"""
import pickle
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v2paths  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
SEEDS = v2paths.SEEDS
SPECS = {"11a": "Baseline lag 1", "11b": "Extended lag 1"}
MODELS = ["logistic_regression", "decision_tree", "random_forest", "xgboost", "lightgbm", "mlp"]
CONFIGS = ["micro", "macro", "integrated"]
ALPHAS = [0.7, 0.8, 0.9]
YEARS = [2011, 2012]


def f1_threshold(y, p):  # identical to ews_common.f1_optimal_threshold
    pr, rc, th = precision_recall_curve(y, p)
    f1 = 2 * pr * rc / (pr + rc + 1e-9)
    return float(th[np.argmax(f1[:-1])])


def rates(y, p, tau):
    y = np.asarray(y); a = np.asarray(p) >= tau
    mr = ((~a) & (y == 1)).sum() / max((y == 1).sum(), 1)
    far = (a & (y == 0)).sum() / max((y == 0).sum(), 1)
    return mr, far


def loss_threshold(y, p, alpha):
    """Threshold minimising alpha*MR + (1-alpha)*FAR on (y, p); candidates are the observed scores
    (alarm when p >= tau) plus one above the maximum (never alarm). Ties: the highest threshold."""
    cands = np.unique(np.r_[p, np.max(p) + 1e-9])
    best, best_tau = np.inf, None
    for tau in cands:
        mr, far = rates(y, p, tau)
        L = alpha * mr + (1 - alpha) * far
        if L <= best + 1e-12:
            best, best_tau = L, tau
    return best_tau


rows, check = [], []
for seed, repo in SEEDS.items():
    for nb, spec in SPECS.items():
        ps = pickle.load(open(repo / f"outputs/results/{nb}/proba_store_final.pkl", "rb"))
        res = pd.read_excel(repo / f"outputs/results/{nb}/results_{nb}_final.xlsx", sheet_name="all_results")
        res = res[res.variant == "baseline_t1"].set_index(["model", "dataset", "test_year"])
        for mdl in MODELS:
            for cfg in CONFIGS:
                for yr in YEARS:
                    kp, kt = (mdl, cfg, yr - 1, "baseline_t1"), (mdl, cfg, yr, "baseline_t1")
                    if kp not in ps or kt not in ps:
                        continue
                    yp, pp = map(np.asarray, ps[kp]); yt, pt = map(np.asarray, ps[kt])
                    tf = f1_threshold(yp, pp)
                    stored = res.loc[(mdl, cfg, yr), "best_threshold"]
                    check.append(abs(tf - stored))
                    mr_f, far_f = rates(yt, pt, tf)
                    for a in ALPHAS:
                        tl = loss_threshold(yp, pp, a)
                        mr_l, far_l = rates(yt, pt, tl)
                        rows.append(dict(seed=seed, spec=spec, model=mdl, config=cfg, year=yr, alpha=a,
                                         thr_f1=tf, thr_loss=tl,
                                         mr_f1=mr_f, far_f1=far_f, L_f1=a * mr_f + (1 - a) * far_f,
                                         mr_loss=mr_l, far_loss=far_l, L_loss=a * mr_l + (1 - a) * far_l,
                                         L_always=1 - a, L_never=a))
r = pd.DataFrame(rows)
r["useful_f1"] = np.minimum(r.alpha, 1 - r.alpha) - r.L_f1
r["useful_loss"] = np.minimum(r.alpha, 1 - r.alpha) - r.L_loss

lines = [f"F1 threshold reproduction vs stored best_threshold: max abs diff {max(check):.2e} over {len(check)} fits", ""]
# model mean over 2011-2012, then six-model mean; per seed then range over seeds
m = r.groupby(["spec", "alpha", "config", "seed"])[["L_f1", "L_loss", "mr_f1", "far_f1", "mr_loss", "far_loss", "useful_f1", "useful_loss"]].mean()
summ = m.groupby(["spec", "alpha", "config"]).agg(["min", "max"]).round(3)
lines.append("Six-model mean over 2011-2012, bank-years, range over five seeds (min, max):")
pd.set_option("display.width", 250)
lines.append(summ[["L_f1", "L_loss", "useful_f1", "useful_loss"]].to_string())
lines.append("\nMiss and false-alarm rates under each rule (range over seeds):")
lines.append(summ[["mr_f1", "far_f1", "mr_loss", "far_loss"]].to_string())

# ordering of configurations per seed under each rule
lines.append("\nConfiguration with the lowest six-model mean loss, per seed:")
for rule in ["L_f1", "L_loss"]:
    best = m[rule].unstack("config").idxmin(axis=1).unstack("seed")
    lines.append(f"-- {rule}\n{best.to_string()}")

# share of model fits where the loss rule beats the F1 rule
w = r.assign(better=r.L_loss < r.L_f1 - 1e-12, worse=r.L_loss > r.L_f1 + 1e-12)
lines.append("\nShare of model-year fits where the loss rule gives lower / higher realised loss than F1:")
lines.append(w.groupby(["spec", "alpha"])[["better", "worse"]].mean().round(3).to_string())
lines.append("\nShare of fits where the loss-minimising threshold on t-1 is 'alarm for everyone' (threshold <= min score):")
r["all_alarm"] = r.far_loss >= 0.999
lines.append(r.groupby(["spec", "alpha", "config"]).all_alarm.mean().unstack("config").round(3).to_string())

with pd.ExcelWriter(v2paths.out("fb03_loss_thresholds.xlsx")) as xl:
    r.to_excel(xl, sheet_name="per_fit", index=False)
    m.round(4).to_excel(xl, sheet_name="six_model_mean_per_seed")
    summ.to_excel(xl, sheet_name="range_over_seeds")
txt = "\n".join(lines)
v2paths.out("fb03_loss_thresholds.txt").write_text(txt, encoding="utf8")
print(txt)
