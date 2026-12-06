"""Score the equal country-year weighting runs exactly as tools/granularity_all_configs.py does.

Bank-level predictions are averaged per country-year with equal weights, AUROC is computed on bank
rows and on country-years for micro, macro and integrated, averaged over 2010-2012 per model, then
over the six models and over the five without LR. Done for:
  published : outputs/results/<nb>/proba_store_final.pkl in the five v2 trees (read only)
  eqw0      : this branch, weighting off (reproduction check)
  eqw1      : this branch, equal country-year weights
Writes outputs/eqweight/eqw_scores.xlsx in this worktree only. Also reports the reproduction check:
max absolute difference in predictions and AUROCs between eqw0 and published.
Guard: the panel rows of every test year must equal outputs/results/<nb>/test_ids.parquet of that seed's v2 tree.
"""
import pickle
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "tools" / "paper_v2"))
import v2paths  # noqa: E402

PUBLISHED = dict(v2paths.SEEDS)  # the five v2 trees (read only)
SPECS = {"11a": ("Baseline set", "base"), "11b": ("Extended set", "robust")}
MODELS = ["logistic_regression", "decision_tree", "random_forest", "xgboost", "lightgbm", "mlp"]
CONFIGS = ["micro", "macro", "integrated"]
YEARS = [2010, 2011, 2012]


def panel_index(kind):
    # v2: country/year index from the v2 lag-1 panel (row order verified equal to outputs/results/<nb>/test_ids.parquet).
    # outputs/tables/panel_index_*.parquet is a stale copy of the old repo's file (pre entity screen) and is not used.
    return pd.read_parquet(HERE / f"data/engineered/parquet_saves/me_merged_{kind}.parquet", columns=["country_iso", "year"])


def stores():
    for nb in SPECS:
        for seed, repo in PUBLISHED.items():
            yield nb, seed, "published", repo / f"outputs/results/{nb}/proba_store_final.pkl"
            for run in ("eqw0", "eqw1"):
                yield nb, seed, run, HERE / f"outputs/eqweight/{nb}/seed{seed}_{run}/proba_store_final.pkl"


rows, loaded = [], {}
CHECKED = set()
for nb, seed, run, path in stores():
    if not path.exists():
        continue
    ps = pickle.load(open(path, "rb"))
    loaded[(nb, seed, run)] = ps
    set_name, kind = SPECS[nb]
    df = panel_index(kind)
    for mdl in MODELS:
        for yr in YEARS:
            c = df.loc[df["year"] == yr, "country_iso"].to_numpy()
            for cfg in CONFIGS:
                k = (mdl, cfg, yr, "baseline_t1")
                if k not in ps:
                    continue
                y, p = ps[k]
                assert len(c) == len(y), (nb, seed, run, k)
                if (seed, nb, yr) not in CHECKED:  # row-alignment guard against this seed's v2 tree test_ids
                    v2paths.check_test_rows(PUBLISHED[seed], nb, yr, c)
                    CHECKED.add((seed, nb, yr))
                cy = (pd.DataFrame({"c": c, "y": y, "p": p}).groupby("c")
                      .agg(y=("y", "max"), p=("p", "mean")))
                rows.append({"nb": nb, "set": set_name, "seed": seed, "run": run, "model": mdl,
                             "year": yr, "config": cfg, "bank_rows": roc_auc_score(y, p),
                             "per_country": roc_auc_score(cy["y"], cy["p"]), "n_cty": len(cy)})

r = pd.DataFrame(rows)
per_model = r.groupby(["nb", "seed", "run", "config", "model"])[["bank_rows", "per_country"]].mean()
allm = per_model.groupby(["nb", "seed", "run", "config"]).mean()
nolr = per_model.drop(index="logistic_regression", level="model").groupby(
    ["nb", "seed", "run", "config"]).mean()

# --- reproduction check: eqw0 against published, per stored window ---------------------------------
rep = []
for (nb, seed, run), ps in loaded.items():
    if run != "eqw0" or (nb, seed, "published") not in loaded:
        continue
    pub = loaded[(nb, seed, "published")]
    for k in pub:
        if k not in ps:
            rep.append({"nb": nb, "seed": seed, "key": str(k), "missing": True})
            continue
        (y0, p0), (y1, p1) = pub[k], ps[k]
        rep.append({"nb": nb, "seed": seed, "key": str(k), "missing": False,
                    "labels_equal": list(y0) == list(y1),
                    "max_abs_dproba": float(np.max(np.abs(np.asarray(p0) - np.asarray(p1)))),
                    "d_auroc": roc_auc_score(y1, p1) - roc_auc_score(y0, p0)})
rep = pd.DataFrame(rep)

pd.set_option("display.width", 220)
for name, t in [("ALL SIX MODELS", allm), ("WITHOUT LR", nolr)]:
    print(f"\n===== {name} =====")
    for unit in ["bank_rows", "per_country"]:
        print(f"-- {unit}")
        print(t[unit].unstack("config")[CONFIGS].round(3).to_string())
if len(rep):
    print("\n===== REPRODUCTION (eqw0 vs published, all variants and windows) =====")
    print(rep.groupby(["nb", "seed"]).agg(windows=("key", "size"), missing=("missing", "sum"),
                                          labels_equal=("labels_equal", "all"),
                                          max_abs_dproba=("max_abs_dproba", "max"),
                                          max_abs_dauroc=("d_auroc", lambda s: s.abs().max())).to_string())

out = HERE / "outputs/eqweight/eqw_scores.xlsx"
with pd.ExcelWriter(out) as w:
    allm.round(4).to_excel(w, sheet_name="all_six")
    nolr.round(4).to_excel(w, sheet_name="without_LR")
    per_model.round(4).to_excel(w, sheet_name="per_model")
    r.to_excel(w, sheet_name="per_year", index=False)
    rep.to_excel(w, sheet_name="reproduction", index=False)
print("saved", out)
