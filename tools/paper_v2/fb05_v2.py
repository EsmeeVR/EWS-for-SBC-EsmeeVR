"""Loss-based thresholds over the FULL test window (Wouter 13-10: the loss rule becomes the main rule).

Same rule as fb03 (threshold for year t minimises L_alpha on the predictions for t-1, ties -> highest
threshold), now including the first test year, whose cut-off comes from the refitted calibration window
(fb04, outputs/calib). The F1 rule is recomputed alongside and checked against the stored results, so the
current Table 2 numbers are reproduced first. Read-only on the five seed worktrees.

Output: outputs/v2/fb05_loss_rule_full.xlsx (sheet 'fits': one row per seed/spec/model/config/year/alpha)

v2 copy (06-12-2026): reads the v2 seed trees and the v2 calibration pickles (outputs/v2/calib, from fb04_v2 /
fb04_run_all_v2); writes under outputs/v2/. Computation unchanged.
"""
import pickle
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

MODELS = ["logistic_regression", "decision_tree", "random_forest", "xgboost", "lightgbm", "mlp"]
CONFIGS = ["micro", "macro", "integrated"]


# --- same rules as fb03 (copied: importing fb03 would rerun it) ---
def f1_threshold(y, p):
    """Exact copy of ews_common.f1_optimal_threshold. (fb03's version adds 1e-9 to the denominator, which
    breaks one near-tie differently: seed 99, 11d, MLP, integrated, 2011.)"""
    pr, rc, th = precision_recall_curve(np.asarray(y, dtype=int), p)
    denom = pr + rc
    with np.errstate(invalid="ignore", divide="ignore"):
        f1 = np.where(denom > 0, 2 * pr * rc / denom, 0.0)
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



sys.path.insert(0, str(Path(__file__).resolve().parent))
import v2paths  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
SEEDS = v2paths.SEEDS
SPECS = ["11a", "11b", "11c", "11d"]
ALPHAS = [0.7, 0.8, 0.9]

rows, check = [], []
for seed, repo in SEEDS.items():
    for nb in SPECS:
        ps = pickle.load(open(repo / f"outputs/results/{nb}/proba_store_final.pkl", "rb"))
        cal = pickle.load(open(v2paths.out("calib", f"calib_{nb}_seed{seed}.pkl"), "rb"))
        ps = {**ps, **cal["proba_store"]}  # add the calibration-year predictions
        res = pd.read_excel(repo / f"outputs/results/{nb}/results_{nb}_final.xlsx", sheet_name="all_results")
        res = res[res.variant == "baseline_t1"].set_index(["model", "dataset", "test_year"])
        years = sorted({k[2] for k in ps if k[3] == "baseline_t1" and k[2] > cal["cal_year"]})
        for mdl in MODELS:
            for cfg in CONFIGS:
                for yr in years:
                    yp, pp = map(np.asarray, ps[(mdl, cfg, yr - 1, "baseline_t1")])
                    yt, pt = map(np.asarray, ps[(mdl, cfg, yr, "baseline_t1")])
                    tf = f1_threshold(yp, pp)
                    st = res.loc[(mdl, cfg, yr)]
                    check.append(abs(tf - st["best_threshold"]))
                    mr_f, far_f = rates(yt, pt, tf)
                    for a in ALPHAS:
                        tl = loss_threshold(yp, pp, a)
                        mr_l, far_l = rates(yt, pt, tl)
                        rows.append(dict(seed=seed, spec=nb, model=mdl, config=cfg, year=yr, alpha=a,
                                         thr_f1=tf, mr_f1=mr_f, far_f1=far_f, L_f1=a * mr_f + (1 - a) * far_f,
                                         thr_loss=tl, mr_loss=mr_l, far_loss=far_l,
                                         L_loss=a * mr_l + (1 - a) * far_l,
                                         alarm_all_prev=bool(tl <= pp.min())))
fits = pd.DataFrame(rows)
print(f"F1 thresholds vs stored: {len(check)} fits, max diff {max(check):.1e}")
fits.to_excel(v2paths.out("fb05_loss_rule_full.xlsx"), sheet_name="fits", index=False)
