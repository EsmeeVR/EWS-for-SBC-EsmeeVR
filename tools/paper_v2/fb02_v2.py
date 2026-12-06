"""Feedback items #18 (crisis-state persistence benchmark, Wouter 1) and #7 (uncertainty around the headline
country-year AUROC, Wouter 4). Read-only on the five seed repos.

Country-year scoring exactly as tools/granularity_all_configs.py: equal-weight mean of the bank-level
predictions per country-year, AUROC per (model, year), mean over 2010-2012, then over the six models.

Persistence benchmark: score(country, t) = crisis label of the country in t-1 (lag 1) or t-2 (lag 2), from
the Laeven-Valencia crisis panel used for the main labels. It is a recognition benchmark: it uses the ex-post
dated label of the previous year, which a supervisor would only know with a delay.

Beyond-persistence test: in the only year where the benchmark is not perfect (2010: 16 countries were in
crisis in 2009, 6 of them exit before 2010), AUROC of the models within the 16 countries that were in crisis
the year before (continuing vs exited). This asks whether the models carry information that last year's
label does not.

Bootstrap: countries are resampled with replacement (the same draw in all three test years, as a country's
labels and macro data are shared across its banks and correlated over time); 2000 draws; percentile 95% CI
of the six-model mean, and of the paired differences between configurations.

v2 copy (06-12-2026): reads the v2 seed trees via v2paths, writes under feedback-oct/outputs/v2/. Computation unchanged.
Guard (final review): the panel rows of every test year must equal that seed's outputs/results/<nb>/test_ids.parquet.
"""
import pickle
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v2paths  # noqa: E402

MAIN = v2paths.MAIN
SEEDS = v2paths.SEEDS
out = v2paths.out
SPECS = {"Baseline lag 1 (11a)": ("11a", "base", 1), "Extended lag 1 (11b)": ("11b", "robust", 1),
         "Baseline lag 2 (11c)": ("11c", "base_lag2", 2), "Extended lag 2 (11d)": ("11d", "robust_lag2", 2)}
MODELS = ["logistic_regression", "decision_tree", "random_forest", "xgboost", "lightgbm", "mlp"]
CONFIGS = ["micro", "macro", "integrated"]
YEARS = [2010, 2011, 2012]
N_BOOT = 2000

lv = pd.read_parquet(MAIN / "data/crisis/clean/parquet_saves/crisis_panel.parquet")
LAB = lv.set_index(["country_iso3", "year"])["crisis"]


def auc(y, s):
    y = np.asarray(y)
    return roc_auc_score(y, s) if 0 < y.sum() < len(y) else np.nan


def panel_index(kind):
    return pd.read_parquet(MAIN / f"data/engineered/parquet_saves/me_merged_{kind}.parquet", columns=["country_iso", "year"])


# ---- country-year scores: (seed, spec, model, config, year) -> Series indexed by country (mean prob), labels
cy_scores, cy_labels = {}, {}
CHECKED = set()
for seed, repo in SEEDS.items():
    for spec, (nb, panel, lag) in SPECS.items():
        ps = pickle.load(open(repo / f"outputs/results/{nb}/proba_store_final.pkl", "rb"))
        df = panel_index(panel)
        for yr in YEARS:
            c = df.loc[df["year"] == yr, "country_iso"].to_numpy()
            for mdl in MODELS:
                for cfg in CONFIGS:
                    k = (mdl, cfg, yr, "baseline_t1")
                    if k not in ps:
                        continue
                    y, p = ps[k]
                    assert len(c) == len(y), (seed, spec, k)
                    if (seed, nb, yr) not in CHECKED:  # row-alignment guard against this seed's test_ids
                        v2paths.check_test_rows(repo, nb, yr, c)
                        CHECKED.add((seed, nb, yr))
                    g = pd.DataFrame({"c": c, "y": y, "p": p}).groupby("c").agg(y=("y", "max"), p=("p", "mean"))
                    cy_scores[(seed, spec, mdl, cfg, yr)] = g["p"]
                    cy_labels[(spec, yr)] = g["y"]

# lag-2 runs evaluate 2011-2012 only (no 2010 window), so the test years are taken per specification
SPEC_YEARS = {spec: sorted(yr for (sp, yr) in cy_labels if sp == spec) for spec in SPECS}

# sanity: the panel labels per country-year equal the L-V crisis panel
for (spec, yr), y in cy_labels.items():
    lvv = LAB.reindex(pd.MultiIndex.from_arrays([y.index, [yr] * len(y)])).to_numpy()
    assert (lvv == y.to_numpy()).all(), (spec, yr)



def boot_auc(y, s, D):
    """AUROC (ties count one half) for every bootstrap draw at once; a country drawn k times counts k times.
    Countries absent in a year (NaN label) are ignored. Equals sklearn's AUROC on the resampled data."""
    yy, ss = y[D], s[D]                                   # (B, n)
    pos = (yy == 1); neg = (yy == 0)
    gt = (ss[:, :, None] > ss[:, None, :]) + 0.5 * (ss[:, :, None] == ss[:, None, :])  # (B, n, n)
    num = (gt * pos[:, :, None] * neg[:, None, :]).sum(axis=(1, 2))
    den = pos.sum(1) * neg.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan)


lines = []

# ---- #18 persistence benchmark
pers_rows = []
for spec, (nb, panel, lag) in SPECS.items():
    for yr in SPEC_YEARS[spec]:
        y = cy_labels[(spec, yr)]
        prev = LAB.reindex(pd.MultiIndex.from_arrays([y.index, [yr - lag] * len(y)])).to_numpy()
        pers_rows.append(dict(spec=spec, year=yr, countries=len(y), crisis=int(y.sum()),
                              in_crisis_t_minus_lag=int(prev.sum()),
                              exited=int(((prev == 1) & (y.to_numpy() == 0)).sum()),
                              persistence_auroc=auc(y, prev)))
pers = pd.DataFrame(pers_rows)
pers_mean = pers.groupby("spec").persistence_auroc.mean()

# model country-year AUROC, mean over years then models
rows = []
for (seed, spec, mdl, cfg, yr), s in cy_scores.items():
    rows.append(dict(seed=seed, spec=spec, model=mdl, config=cfg, year=yr, auroc=auc(cy_labels[(spec, yr)], s.to_numpy())))
r = pd.DataFrame(rows)
per_model = r.groupby(["seed", "spec", "config", "model"]).auroc.mean()
six = per_model.groupby(["seed", "spec", "config"]).mean().unstack("config")[CONFIGS]
nolr = per_model.drop(index="logistic_regression", level="model").groupby(["seed", "spec", "config"]).mean().unstack("config")[CONFIGS]

lines.append("=== #18 Persistence benchmark (country-years, test years 2010-2012 at lag 1, 2011-2012 at lag 2) ===")
lines.append(pers.round(3).to_string(index=False))
lines.append("\nMean over test years, persistence vs models (range over five seeds, all six models | without LR):")
for spec in SPECS:
    s6, s5 = six.xs(spec, level="spec"), nolr.xs(spec, level="spec")
    txt = ", ".join(f"{c} {s6[c].min():.3f}-{s6[c].max():.3f} | {s5[c].min():.3f}-{s5[c].max():.3f}" for c in CONFIGS)
    lines.append(f"  {spec}: persistence {pers_mean[spec]:.3f}; {txt}")

# per-year model AUROC (to see where the models stand in 2010, the only year persistence is imperfect)
py = r.groupby(["spec", "config", "year", "seed"]).auroc.mean().groupby(["spec", "config", "year"]).agg(["min", "max"])
lines.append("\nPer-year six-model mean AUROC (range over seeds):")
lines.append(py.round(3).unstack("year").to_string())

# beyond-persistence: within countries in crisis at t-lag, does the model separate continuing from exited?
bp_rows = []
for (seed, spec, mdl, cfg, yr), s in cy_scores.items():
    lag = SPECS[spec][2]
    y = cy_labels[(spec, yr)]
    prev = LAB.reindex(pd.MultiIndex.from_arrays([y.index, [yr - lag] * len(y)])).to_numpy()
    m = prev == 1
    ysub = y.to_numpy()[m]
    if 0 < ysub.sum() < len(ysub):
        bp_rows.append(dict(seed=seed, spec=spec, model=mdl, config=cfg, year=yr, n=int(m.sum()),
                            n_exit=int((ysub == 0).sum()), auroc_within=auc(ysub, s.to_numpy()[m])))
bp = pd.DataFrame(bp_rows)
bp_six = bp.groupby(["spec", "year", "config", "seed"]).auroc_within.mean()
lines.append("\nBeyond persistence: AUROC within countries in crisis at t-lag (continuing vs exited), six-model mean, range over seeds")
lines.append(bp_six.groupby(["spec", "year", "config"]).agg(["min", "max", "mean"]).round(3).to_string())
lines.append("  (n countries / exits per spec-year: " +
             "; ".join(f"{k[0]} {k[1]}: {v[0]}/{v[1]}" for k, v in
                       bp.groupby(["spec", "year"])[["n", "n_exit"]].first().apply(tuple, axis=1).items()) + ")")

# ---- #7 country-cluster bootstrap CIs on country-year AUROC levels and differences
rng = np.random.default_rng(42)
ci_rows = []
for spec in SPECS:
    years = SPEC_YEARS[spec]
    countries = sorted(set().union(*[set(cy_labels[(spec, yr)].index) for yr in years]))
    D = rng.integers(0, len(countries), size=(N_BOOT, len(countries)))
    for seed in SEEDS:
        # matrices per (model, config, year): arrays aligned on `countries`
        point, boots = {}, {}
        for cfg in CONFIGS:
            vals = np.full((N_BOOT, len(MODELS), len(years)), np.nan)
            pt = np.full((len(MODELS), len(years)), np.nan)
            for j, mdl in enumerate(MODELS):
                for t, yr in enumerate(years):
                    k = (seed, spec, mdl, cfg, yr)
                    if k not in cy_scores:
                        continue
                    y = cy_labels[(spec, yr)].reindex(countries).to_numpy()
                    s = cy_scores[k].reindex(countries).to_numpy()
                    ok = ~np.isnan(y)
                    pt[j, t] = auc(y[ok], s[ok])
                    vals[:, j, t] = boot_auc(y, s, D)
            point[cfg] = np.nanmean(np.nanmean(pt, axis=1))
            boots[cfg] = np.nanmean(np.nanmean(vals, axis=2), axis=1)
        for cfg in CONFIGS:
            lo, hi = np.nanpercentile(boots[cfg], [2.5, 97.5])
            ci_rows.append(dict(spec=spec, seed=seed, quantity=cfg, point=point[cfg], lo=lo, hi=hi))
        for a, b_ in [("micro", "integrated"), ("micro", "macro"), ("integrated", "macro")]:
            d = boots[a] - boots[b_]
            lo, hi = np.nanpercentile(d, [2.5, 97.5])
            ci_rows.append(dict(spec=spec, seed=seed, quantity=f"{a} - {b_}", point=point[a] - point[b_], lo=lo, hi=hi,
                                share_draws_positive=(d > 0).mean()))
ci = pd.DataFrame(ci_rows)
# check boot_auc against sklearn on the last (y, s) and five draws
for d in D[:5]:
    o = ~np.isnan(y[d])
    a1 = auc(y[d][o], s[d][o]); a2 = boot_auc(y, s, d[None, :])[0]
    assert (np.isnan(a1) and np.isnan(a2)) or abs(a1 - a2) < 1e-12, (a1, a2)
lines.append("\n=== #7 Country-cluster bootstrap 95% CI, country-year AUROC (six-model mean over 2010-2012), 2000 draws ===")
lines.append(ci.round(3).to_string(index=False))

with pd.ExcelWriter(out("fb02_persistence_and_cis.xlsx")) as xl:
    pers.to_excel(xl, sheet_name="persistence", index=False)
    six.round(4).to_excel(xl, sheet_name="models_six")
    nolr.round(4).to_excel(xl, sheet_name="models_noLR")
    r.to_excel(xl, sheet_name="per_model_year", index=False)
    bp.to_excel(xl, sheet_name="beyond_persistence", index=False)
    ci.round(4).to_excel(xl, sheet_name="bootstrap_ci", index=False)
txt = "\n".join(lines)
sys.stdout.reconfigure(encoding="utf-8")
out("fb02_persistence_and_cis.txt").write_text(txt, encoding="utf8")
print(txt)
