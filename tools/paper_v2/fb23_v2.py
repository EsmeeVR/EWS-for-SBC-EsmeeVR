"""fb23 (01-12-2026): does each bank-level indicator work at bank level, or does it mostly tell the model which
country a bank is in? Extends fb21 (same data, same direction rule) on request of Esmee, after NIM turned out to
have a consistent sign in all models and seeds but to fail the shape test.

Micro configuration, baseline set, lag 1 (11a), variant baseline_t1, test years 2011-2012, five seeds. Uses the
saved SHAP values of the main run (no refits). Read-only on the seed folders. Per indicator:
  - rank / share: as fb21 (within-model share of mean |SHAP|, averaged over the six models)
  - sign: in how many of the 30 model-seed fits the Spearman rho(value, SHAP) is negative / positive
  - monotone: in how many of the 30 fits the quintile profile does not reverse (fb21 rule, tol 10%)
  - profile: per quintile of the indicator, the mean SHAP divided by that model's SHAP std, median over the
    30 fits (sign pattern only; scales differ by model)
  - between: share of the indicator's variance (test years) that lies between countries (eta squared)
  - rho_within: Spearman rho(value, SHAP) after subtracting the country mean from both, median over 30 fits.
    Close to rho_all: the relation also holds within countries. Near zero: the indicator mainly separates
    countries.
  - crisis vs other: median value in crisis country-years and in the others; region medians (CEE vs West).
Writes aggregates only: outputs/fb23_indicator_country_check.csv.

v2 copy (06-12-2026): seed trees and panel from v2paths, output under outputs/v2/. Computation unchanged.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v2paths  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
SEEDS = v2paths.SEEDS
MAIN = v2paths.MAIN
YEARS = [2011, 2012]
CEE = {"BGR", "CZE", "EST", "HRV", "HUN", "LTU", "LVA", "POL", "ROU", "SVN", "SVK"}
LABEL = {"r_cti": "Cost-to-income", "x_loans_gross": "Gross loans", "x_ib_liab": "Interbank liabilities",
         "inc_nii": "Net interest income", "p_nim": "Net interest margin", "inc_op": "Operating income",
         "p_roa": "ROA", "p_roe": "ROE", "x_dep": "Customer deposits", "c_eqratio": "Equity ratio",
         "l_assets": "Log total assets", "l_loans": "Log gross loans", "r_loans_assets": "Loans-to-assets",
         "r_dep_liab": "Deposits-to-liabilities", "c_leverage": "Leverage"}


def spearman(x, y):
    xr, yr = pd.Series(x).rank().to_numpy(), pd.Series(y).rank().to_numpy()
    return np.nan if xr.std() == 0 or yr.std() == 0 else float(np.corrcoef(xr, yr)[0, 1])


def profile(v, s):
    d = pd.DataFrame({"v": v, "s": s}).dropna()
    return d.groupby(pd.qcut(d.v.rank(method="first"), 5, labels=False), observed=True).s.mean().to_numpy()


def monotone(prof, tol=0.10):
    steps = np.diff(prof)
    big = steps[np.abs(steps) > tol * (prof.max() - prof.min())]
    return len(set(np.sign(big))) <= 1


panel = pd.read_parquet(MAIN / "data/engineered/parquet_saves/me_merged_base.parquet")
fits = []
for seed, repo in SEEDS.items():
    sv = pd.read_parquet(repo / "outputs/attribution/outputs_11a/shap_values_11a.parquet")
    sv = sv[(sv.variant == "baseline_t1") & (sv.feature_set == "micro") & sv.test_year.isin(YEARS)]
    cols = [c for c in sv.columns if c.startswith("shap_") and sv[c].notna().any()]
    feats = [c[5:] for c in cols]
    m = sv.merge(panel[["bank_id", "year", "country_iso"] + feats], on=["bank_id", "year"], how="left",
                 suffixes=("", "_v"))
    for mod, g in m.groupby("model_name"):
        imp = g[cols].abs().mean()
        for f in feats:
            d = g[["country_iso", f, f"shap_{f}"]].dropna()
            sd = d[f"shap_{f}"].std()
            used = sd > 0  # a model that never uses the indicator has no profile, sign or shape
            prof = profile(d[f], d[f"shap_{f}"]) / sd if used else np.full(5, np.nan)
            dv = d[f] - d.groupby("country_iso")[f].transform("mean")
            ds = d[f"shap_{f}"] - d.groupby("country_iso")[f"shap_{f}"].transform("mean")
            fits.append(dict(seed=seed, model=mod, feature=f, share=100 * imp[f"shap_{f}"] / imp.sum(),
                             rho=spearman(d[f], d[f"shap_{f}"]) if used else np.nan,
                             rho_within=spearman(dv, ds) if used else np.nan,
                             mono=monotone(prof) if used else np.nan, **{f"q{i+1}": p for i, p in enumerate(prof)}))
r = pd.DataFrame(fits)
r["rank"] = (r.groupby(["seed", "feature"]).share.mean().groupby("seed").rank(ascending=False)
             .reindex(pd.MultiIndex.from_frame(r[["seed", "feature"]])).to_numpy())

p = panel[panel.year.isin(YEARS)].copy()
p["region"] = np.where(p.country_iso.isin(CEE), "CEE", "West")
rows = []
for f, g in r.groupby("feature"):
    v = p[["country_iso", "crisis", "region", f]].dropna()
    between = v.groupby("country_iso")[f].transform("mean").var() / v[f].var()
    rows.append(dict(indicator=LABEL.get(f, f), rank_min=int(g["rank"].min()), rank_max=int(g["rank"].max()),
                     share=g.share.mean(), neg=int((g.rho < 0).sum()), pos=int((g.rho > 0).sum()),
                     used=int(g.mono.notna().sum()), monotone=int(g.mono.sum()), rho_all=g.rho.median(), rho_within=g.rho_within.median(),
                     between=between, **{f"q{i}": g[f"q{i}"].median() for i in range(1, 6)},
                     med_crisis=v.loc[v.crisis == 1, f].median(), med_other=v.loc[v.crisis == 0, f].median(),
                     med_cee=v.loc[v.region == "CEE", f].median(), med_west=v.loc[v.region == "West", f].median()))
out = pd.DataFrame(rows).sort_values("rank_min")
out.to_csv(v2paths.out("fb23_indicator_country_check.csv"), index=False)
pd.set_option("display.width", 250)
print(out.round(2).to_string(index=False))
print("\nRegion counts (country-years with crisis=1):", p.groupby("region").apply(
    lambda d: d.drop_duplicates(["country_iso", "year"]).crisis.sum()).to_dict())
