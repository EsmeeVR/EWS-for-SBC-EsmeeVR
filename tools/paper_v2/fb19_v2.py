r"""Section 5.3 (attribution and interactions) on the main window 2011-2012, five seeds (15-11-2026).

Read-only on the five seed worktrees. Everything is recomputed from stored outputs, with the methods of the
notebooks, so the 2010-2012 run must reproduce the numbers now in 5.3 (validation), and the 2011-2012 run gives
the new numbers.
  - SHAP block shares: NB15 pooled_shares_v. Per model, mean |SHAP| per feature over the test observations,
    turned into a within-model share, then averaged over the six models (integrated configuration).
  - Micro-configuration ranking: same shares in the micro configuration, top features per seed.
  - Friedman's H^2: h_statistic_<nb>.parquet (centred h2), median and share of pairs >= 0.10 per seed.
  - LR product terms: results xlsx, sheet h3_raw (integrated_h3) against all_results (integrated LR).
  - Regime split: NB14 cells 36-37. Gain = AUROC(integrated) - AUROC(macro) per model and regime; regimes are
    GDP growth < 0 (baseline sets) or credit gap above its test-period median (extended sets); MIN_POSITIVES 10;
    country-cluster bootstrap for the gap, as NB14 (cluster_bootstrap_auroc_diff, seed of the worktree).
Expected 2010-2012 values (paper, 5.3): bank-level share 10.2% (baseline) / 6.1% (extended), four macro
additions ~30% with NFA change largest, three bank-level additions ~1%; top-3 micro l_assets, p_roe, p_roa;
H^2 median 0, >= 0.10 at lag 1 at most 1.6% (MLP only), lag 2 at most 1.5%; product terms 0.739 -> 0.724 and
0.767 -> 0.763; regime: baseline lag 1 gain never larger in recession; at most 8% significant.
Outputs: outputs/fb19/fb19_attribution.xlsx and fb19_attribution.txt.

v2 copy (06-12-2026): seed trees from v2paths, outputs under outputs/v2/fb19/. Computation unchanged. The 2010-12 'expected values' in the docstring are the OLD-repo values and are not expected to hold on v2.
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
REPOS = v2paths.SEEDS
OUT = v2paths.out("fb19")
SPECS = {"11a": ("Baseline, lag 1", "base", "NGDP_RPCH", "gdp"), "11b": ("Extended, lag 1", "robust", "credit_gap", "gap"),
         "11c": ("Baseline, lag 2", "base_lag2", "NGDP_RPCH", "gdp"), "11d": ("Extended, lag 2", "robust_lag2", "credit_gap", "gap")}
WINDOWS = {"2010-12": [2010, 2011, 2012], "2011-12": [2011, 2012]}
MODELS = ["logistic_regression", "decision_tree", "random_forest", "xgboost", "lightgbm", "mlp"]
MACRO_FEATURES = {'NGDP_RPCH', 'NGDPD', 'PCPIPCH', 'LUR', 'BCA_NGDPD', 'BIS_REER', 'RXF11FX_REVS', 'reer_g', 'fx_g',
                  'FS.AST.PRVT.GD.ZS', 'FM.AST.NFRG.CN', 'nfa_gdp', 'credit_g', 'credit_gap'}   # NB15 cell 2
MACRO_ADDED = {'FS.AST.PRVT.GD.ZS', 'credit_g', 'credit_gap', 'nfa_gdp'}                       # extended-set additions
MICRO_ADDED = {'r_loans_dep', 'cr_impchg', 'l_obsi'}
sys.path.insert(0, str(REPOS[42] / "notebooks"))
from ews_common import cluster_bootstrap_auroc_diff   # noqa: E402  (same function in every seed copy; seed passed explicitly)

lines = []
def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); lines.append(s)

sheets = {}

# ------------------------------------------------------------------ SHAP shares
share_rows, rank_rows = [], []
for seed, repo in REPOS.items():
    for nb in SPECS:
        df = pd.read_parquet(repo / f"outputs/attribution/outputs_{nb}/shap_values_{nb}.parquet")
        df = df[df["variant"] == "baseline_t1"]
        cols = [c for c in df.columns if c.startswith("shap_")]
        for wname, yrs in WINDOWS.items():
            if nb in ("11c", "11d") and wname == "2010-12":
                continue                                  # lag 2 has no 2010 test year
            for fs in ("integrated", "micro"):
                d = df[(df["feature_set"] == fs) & df["test_year"].isin(yrs)]
                per_model = {}
                for m, sub in d.groupby("model_name"):
                    imp = sub[cols].abs().mean()
                    imp = imp[imp > 0]
                    per_model[m] = imp / imp.sum()        # within-model share
                assert set(per_model) == set(MODELS), (seed, nb, fs, set(per_model))
                sh = pd.DataFrame(per_model).fillna(0)    # feature x model
                sh.index = [i.replace("shap_", "") for i in sh.index]
                if fs == "integrated":
                    micro = [f for f in sh.index if f not in MACRO_FEATURES]
                    blk = sh.loc[micro].sum()             # micro block share per model
                    row = {"seed": seed, "nb": nb, "window": wname, "micro_block_mean": blk.mean(),
                           **{f"micro_{m}": blk[m] for m in MODELS}}
                    if nb in ("11b", "11d"):
                        add = [f for f in sh.index if f in MACRO_ADDED]
                        row["macro_added_share"] = sh.loc[add].sum().mean()
                        row["largest_macro_added"] = sh.loc[add].mean(axis=1).idxmax()
                        row["micro_added_share"] = sh.loc[[f for f in sh.index if f in MICRO_ADDED]].sum().mean()
                    share_rows.append(row)
                else:
                    mean_share = sh.mean(axis=1).sort_values(ascending=False)
                    rank_rows.append({"seed": seed, "nb": nb, "window": wname,
                                      **{f"rank{i+1}": f"{k} {v:.3f}" for i, (k, v) in enumerate(mean_share.head(5).items())}})
shares = pd.DataFrame(share_rows)
ranks = pd.DataFrame(rank_rows)
sheets["shap_block_shares"], sheets["micro_config_ranks"] = shares, ranks
say("=== SHAP: bank-level block share in the integrated configuration (mean of within-model shares) ===")
for (nb, w), g in shares.groupby(["nb", "window"]):
    s42 = g[g.seed == 42].iloc[0]
    extra = ""
    if "macro_added_share" in g and not g.macro_added_share.isna().all():
        extra = (f" | macro additions seed42 {s42.macro_added_share:.3f} (range {g.macro_added_share.min():.3f}-{g.macro_added_share.max():.3f}),"
                 f" largest {sorted(g.largest_macro_added.unique())} | micro additions {g.micro_added_share.min():.3f}-{g.micro_added_share.max():.3f}")
    say(f"{nb} {w}: seed42 {s42.micro_block_mean:.3f} range {g.micro_block_mean.min():.3f}-{g.micro_block_mean.max():.3f}"
        f" | per model seed42 " + ", ".join(f"{m[:4]} {s42['micro_' + m]:.3f}" for m in MODELS) + extra)
say("\n=== Micro configuration: top-5 features per seed ===")
say(ranks.to_string(index=False))

# ------------------------------------------------------------------ Friedman's H^2
h_rows = []
for seed, repo in REPOS.items():
    for nb in SPECS:
        h = pd.read_parquet(repo / f"outputs/attribution/outputs_{nb}/h_statistic_{nb}.parquet")
        h = h[h["variant"] == "baseline_t1"]
        for wname, yrs in WINDOWS.items():
            d = h[h["test_year"].isin(yrs)]
            if d.empty or (nb in ("11c", "11d") and wname == "2010-12"):
                continue
            big = d[d.h2 >= 0.10]
            h_rows.append({"seed": seed, "nb": nb, "window": wname, "n_pairs": len(d), "median": d.h2.median(),
                           "share_ge_010": (d.h2 >= 0.10).mean(), "models_ge_010": ",".join(sorted(big.model_name.unique()))})
hs = pd.DataFrame(h_rows)
sheets["h_statistic"] = hs
say("\n=== Friedman's H^2 (centred), per seed ===")
for (nb, w), g in hs.groupby(["nb", "window"]):
    say(f"{nb} {w}: median max {g['median'].max():.4f} | share >= 0.10 max {g.share_ge_010.max():.3%} | models {sorted(set(','.join(g.models_ge_010).split(',')) - {''})}")

# ------------------------------------------------------------------ LR product terms
p_rows = []
for seed, repo in REPOS.items():
    for nb in SPECS:
        x = pd.read_excel(repo / f"outputs/results/{nb}/results_{nb}_final.xlsx", sheet_name=None)
        a, hr = x["all_results"], x["h3_raw"]
        for wname, yrs in WINDOWS.items():
            if nb in ("11c", "11d") and wname == "2010-12":
                continue
            base = a[(a.model == "logistic_regression") & (a.dataset == "integrated") & (a.variant == "baseline_t1") & a.test_year.isin(yrs)]
            prod = hr[hr.dataset.astype(str).eq("integrated_h3") & hr.test_year.isin(yrs)]
            p_rows.append({"seed": seed, "nb": nb, "window": wname, "lr_integrated": base.auroc.mean(),
                           "lr_with_products": prod.auroc.mean(), "n_years": base.test_year.nunique()})
pt = pd.DataFrame(p_rows)
sheets["product_terms"] = pt
say("\n=== LR product terms: integrated LR without -> with the three product terms ===")
for (nb, w), g in pt.groupby(["nb", "window"]):
    s42 = g[g.seed == 42].iloc[0]
    say(f"{nb} {w}: seed42 {s42.lr_integrated:.3f} -> {s42.lr_with_products:.3f} | falls in {(g.lr_with_products < g.lr_integrated).sum()}/5 seeds")

# ------------------------------------------------------------------ regime split
r_rows = []
for seed, repo in REPOS.items():
    for nb, (lab, kind, rcol, rtype) in SPECS.items():
        ps = pickle.load(open(repo / f"outputs/results/{nb}/proba_store_final.pkl", "rb"))
        df = pd.read_parquet(repo / f"data/engineered/parquet_saves/me_merged_{kind}.parquet")
        for wname, yrs in WINDOWS.items():
            if nb in ("11c", "11d") and wname == "2010-12":
                continue
            if rtype == "gdp":
                lab_f = lambda v: np.nan if pd.isna(v) else ("recession" if v < 0 else "expansion")
            else:
                med = df[df["year"].isin(yrs)][rcol].median()          # median over the evaluation window, as NB14
                lab_f = lambda v, med=med: np.nan if pd.isna(v) else ("high_gap" if v > med else "low_gap")
            frames = []
            for ty in yrs:
                test = df[df["year"] == ty].reset_index(drop=True)
                reg = test[rcol].apply(lab_f)
                for m in MODELS:
                    ks = [(m, c, ty, "baseline_t1") for c in ("integrated", "micro", "macro")]
                    if not all(k in ps for k in ks):
                        continue
                    y, pi = ps[ks[0]]; _, pmi = ps[ks[1]]; _, pma = ps[ks[2]]
                    assert len(y) == len(test)
                    frames.append(pd.DataFrame({"model": m, "country_iso": test["country_iso"].values, "crisis": list(y),
                                                "regime": reg.values, "pi": list(pi), "pma": list(pma)}))
            pred = pd.concat(frames, ignore_index=True).dropna(subset=["regime"])
            for (m, rg), g in pred.groupby(["model", "regime"]):
                if g.crisis.sum() < 10:
                    continue
                b = cluster_bootstrap_auroc_diff(g["crisis"], g["pi"], g["pma"], g["country_iso"], seed=seed)
                r_rows.append({"seed": seed, "nb": nb, "window": wname, "model": m, "regime": rg,
                               "gain": roc_auc_score(g.crisis, g.pi) - roc_auc_score(g.crisis, g.pma), "p": b["p"],
                               "n_crisis_countries": g.loc[g.crisis == 1, "country_iso"].nunique()})
        say(f"regime split done: seed {seed} {nb}")
rg = pd.DataFrame(r_rows)
sheets["regime_split"] = rg
say("\n=== Regime split: mean gain (integrated - macro) over models, per seed, and share significant ===")
for (nb, w), g in rg.groupby(["nb", "window"]):
    m = g.groupby(["seed", "regime"]).gain.mean().unstack()
    regs = list(m.columns)
    first = "recession" if "recession" in regs else "high_gap"
    other = [r for r in regs if r != first][0]
    larger_first = int((m[first] > m[other]).sum())
    sig = g.groupby("seed").p.apply(lambda p: (p < 0.05).mean()).max()
    say(f"{nb} {w}: gain larger in {first} in {larger_first}/5 seeds | max share significant per seed {sig:.1%} |"
        f" crisis countries per regime {g.groupby('regime').n_crisis_countries.agg(['min','max']).to_dict()}")

with pd.ExcelWriter(v2paths.out("fb19", "fb19_attribution.xlsx")) as w:
    for k, v in sheets.items():
        v.to_excel(w, sheet_name=k[:31], index=False)
v2paths.out("fb19", "fb19_attribution.txt").write_text("\n".join(lines), encoding="utf-8")
say("\nALL DONE, written to", OUT.parent)
