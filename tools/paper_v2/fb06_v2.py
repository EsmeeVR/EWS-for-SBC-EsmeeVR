"""Recompute the main results on the shared test window 2011-2012 (decided 28-10: lag 1 and lag 2 side by side,
so every comparison uses the years both lags have). Read-only on the five seed worktrees; nothing is refitted.

Sources (all stored outputs of the final five-seed run, plus the fb05 loss-rule file):
  A. bank-year AUROC/AUPRC per model and test year: outputs/results/{nb}/results_{nb}_final.xlsx (all_results,
     variants baseline_t1 and rt1; model 'lr_no_dummies'; sheet h3_raw for the LR with product terms)
  B. loss rule and F1 rule per fit: feedback-oct/outputs/fb05_loss_rule_full.xlsx (sheet fits)
  C. country-year scoring, country-level macro model (12a_gran/12b_gran), region rule and the country-cluster
     bootstrap, as in fb02 / tools/granularity_all_configs.py / tools/region_benchmark_testyears.py, but the
     panel index is only READ here (those tools write it to the worktree).
Every quantity is computed on 2011-2012 and, where lag 1 has it, also on 2010-2012 (for the supplement table and
to show what moves).

Output: feedback-oct/outputs/v2/window2011/fb06_window_2011.xlsx + fb06_window_2011.txt

v2 copy (06-12-2026): reads the v2 seed trees and outputs/v2/fb05_loss_rule_full.xlsx; writes under
outputs/v2/window2011/. Computation unchanged.
Guards (final review): the panel rows of every test year must equal that seed's outputs/results/<nb>/test_ids.parquet;
no fallback to the stale outputs/tables/panel_index_<kind>.parquet (raises if the v2 panel is missing).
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
MAIN = v2paths.MAIN
SEEDS = v2paths.SEEDS
# spec -> (notebook, panel index, lag, country-level macro model or None)
SPECS = {"base_l1": ("11a", "base", 1, "12a_gran"), "ext_l1": ("11b", "robust", 1, "12b_gran"),
         "base_l2": ("11c", "base_lag2", 2, None), "ext_l2": ("11d", "robust_lag2", 2, None)}
MODELS = ["logistic_regression", "decision_tree", "random_forest", "xgboost", "lightgbm", "mlp"]
CONFIGS = ["micro", "macro", "integrated"]
WINDOWS = {"2011-12": [2011, 2012], "2010-12": [2010, 2011, 2012]}
WEST = {"AUT", "BEL", "DNK", "FIN", "FRA", "DEU", "GRC", "IRL", "ITA", "LUX", "NLD", "PRT", "ESP", "SWE"}
N_BOOT = 2000
lines = []


def say(*a):
    lines.append(" ".join(str(x) for x in a))


def auc(y, s):
    y = np.asarray(y)
    return roc_auc_score(y, s) if 0 < y.sum() < len(y) else np.nan


def seed_range(s):
    """'min-max' over seeds of a Series indexed by seed."""
    return f"{s.min():.3f}-{s.max():.3f}"


# ============================ A. bank-year AUROC / AUPRC ============================
res = []
for seed, repo in SEEDS.items():
    for spec, (nb, _, _, _) in SPECS.items():
        x = pd.read_excel(repo / f"outputs/results/{nb}/results_{nb}_final.xlsx", sheet_name=None)
        a = x["all_results"][["model", "variant", "dataset", "test_year", "auroc", "auprc"]].copy()
        h = x["h3_raw"][["model", "dataset", "test_year", "auroc", "auprc"]].copy()
        h["variant"] = "baseline_t1"
        for d in (a, h):
            d["seed"], d["spec"] = seed, spec
            res.append(d)
res = pd.concat(res, ignore_index=True).rename(columns={"dataset": "config", "test_year": "year"})

A_rows = []
for wname, yrs in WINDOWS.items():
    r = res[res.year.isin(yrs)]
    # mean over the test years per (seed, spec, variant, model, config); lag 2 has no 2010, so skip that combo
    pm = r.groupby(["seed", "spec", "variant", "model", "config"])[["auroc", "auprc"]].mean()
    nyears = r.groupby(["seed", "spec", "variant", "model", "config"]).year.nunique()
    pm = pm[nyears == len(yrs)]
    pm["window"] = wname
    A_rows.append(pm.reset_index())
A = pd.concat(A_rows, ignore_index=True)
A.to_csv(v2paths.out("window2011", "A_bankyear_per_model.csv"), index=False)


def means(df, models):
    d = df[df.model.isin(models)]
    return d.groupby(["window", "spec", "variant", "seed", "config"])[["auroc", "auprc"]].mean().reset_index()


six = means(A, MODELS)
five = means(A, [m for m in MODELS if m != "logistic_regression"])

say("=" * 100)
say("A. BANK-YEAR DISCRIMINATION (mean over test years, then over models; range over five seeds)")
say("=" * 100)
for wname in WINDOWS:
    for variant in ["baseline_t1", "rt1"]:
        say(f"\n--- window {wname}, variant {variant} ---")
        for label, t in [("six models", six), ("without LR", five)]:
            for spec in SPECS:
                d = t[(t.window == wname) & (t.variant == variant) & (t.spec == spec)]
                if d.empty:
                    continue
                pv = d.pivot(index="seed", columns="config", values="auroc")[CONFIGS]
                pq = d.pivot(index="seed", columns="config", values="auprc")[CONFIGS]
                order = pv.apply(lambda r: " > ".join(r.sort_values(ascending=False).index), axis=1)
                s42 = pv.loc[42]
                say(f"{label:11s} {spec}: AUROC seed42 mi {s42.micro:.3f} ma {s42.macro:.3f} in {s42.integrated:.3f} | "
                    f"range mi {seed_range(pv.micro)} ma {seed_range(pv.macro)} in {seed_range(pv.integrated)} | "
                    f"micro first {(pv.idxmax(axis=1) == 'micro').sum()}/5, int>mac {(pv.integrated > pv.macro).sum()}/5 | "
                    f"AUPRC seed42 mi {pq.loc[42].micro:.3f} ma {pq.loc[42].macro:.3f} in {pq.loc[42].integrated:.3f}")
                say(f"{'':11s} orderings: {order.value_counts().to_dict()}")

# Table 1 candidate: seed 42, baseline, per model, both lags, 2011-12
say("\n--- Table 1 candidate: seed 42, baseline set, 2011-2012, AUROC / AUPRC per model ---")
t1 = A[(A.window == "2011-12") & (A.variant == "baseline_t1") & (A.seed == 42) & (A.spec.isin(["base_l1", "base_l2"]))]
t1p = t1.pivot_table(index="model", columns=["spec", "config"], values=["auroc", "auprc"])
say(t1p.round(3).to_string())

# LR rows: with vs without dummies, and integrated LR with product terms (lr_h3), per spec, 2011-12
say("\n--- LR ablations, 2011-2012 (range over seeds; seed 42 first) ---")
lr = A[(A.window == "2011-12") & (A.variant == "baseline_t1") & (A.model.isin(["logistic_regression", "lr_no_dummies", "lr_h3"]))]
for spec in SPECS:
    d = lr[lr.spec == spec].pivot_table(index="seed", columns=["model", "config"], values="auroc")
    parts = []
    for col in d.columns:
        parts.append(f"{col[0]}/{col[1]} {d.loc[42, col]:.3f} ({seed_range(d[col])})")
    say(f"{spec}: " + "; ".join(parts))

# ablation Panel A (six-model mean, 2011-12, seed 42 and range): integrated as the full model
say("\n--- #16 Panel A candidate: six-model mean AUROC, 2011-2012, difference from integrated (seed 42; range of the diff) ---")
for spec in SPECS:
    d = six[(six.window == "2011-12") & (six.variant == "baseline_t1") & (six.spec == spec)].pivot(index="seed", columns="config", values="auroc")
    say(f"{spec}: integrated {d.loc[42, 'integrated']:.3f} | macro {d.loc[42, 'macro']:.3f} "
        f"({d.loc[42, 'macro'] - d.loc[42, 'integrated']:+.3f}; {seed_range(d.macro - d.integrated)}) | "
        f"micro {d.loc[42, 'micro']:.3f} ({d.loc[42, 'micro'] - d.loc[42, 'integrated']:+.3f}; {seed_range(d.micro - d.integrated)})")

# ============================ B. loss rule (from fb05) ============================
fits = pd.read_excel(v2paths.out("fb05_loss_rule_full.xlsx"), sheet_name="fits")
fmap = {"11a": "base_l1", "11b": "ext_l1", "11c": "base_l2", "11d": "ext_l2"}
fits["spec"] = fits.spec.map(fmap)
say("\n" + "=" * 100)
say("B. THRESHOLDS: loss rule (main) and F1 rule (sensitivity), six-model means, range over seeds")
say("=" * 100)
B_rows = []
for wname, yrs in WINDOWS.items():
    f = fits[fits.year.isin(yrs)]
    pm = f.groupby(["seed", "spec", "alpha", "model", "config"]).agg(
        n=("year", "nunique"), mr=("mr_loss", "mean"), far=("far_loss", "mean"), L=("L_loss", "mean"),
        thr=("thr_loss", "mean"), mr_f1=("mr_f1", "mean"), far_f1=("far_f1", "mean"), L_f1=("L_f1", "mean"),
        thr_f1=("thr_f1", "mean"), all_alarm=("alarm_all_prev", "mean")).reset_index()
    pm = pm[pm.n == len(yrs)]
    pm["window"] = wname
    B_rows.append(pm)
B = pd.concat(B_rows, ignore_index=True)
B["useful"] = np.minimum(B.alpha, 1 - B.alpha) - B.L
B["useful_f1"] = np.minimum(B.alpha, 1 - B.alpha) - B.L_f1
B.to_csv(v2paths.out("window2011", "B_thresholds_per_model.csv"), index=False)
Bm = B.groupby(["window", "spec", "alpha", "seed", "config"])[["mr", "far", "L", "thr", "mr_f1", "far_f1", "L_f1", "thr_f1", "useful", "useful_f1"]].mean().reset_index()
for wname in WINDOWS:
    for spec in SPECS:
        for alpha in [0.7, 0.8, 0.9]:
            d = Bm[(Bm.window == wname) & (Bm.spec == spec) & (Bm.alpha == alpha)]
            if d.empty:
                continue
            P = {m: d.pivot(index="seed", columns="config", values=m)[CONFIGS] for m in ["mr", "far", "L", "thr", "L_f1", "useful", "useful_f1"]}
            if alpha != 0.8 and not (wname == "2011-12"):
                continue
            say(f"\n[{wname}] {spec} alpha={alpha}")
            for m in ["L", "mr", "far", "thr", "L_f1"]:
                p = P[m]
                best = (p.idxmin(axis=1) if m != "thr" else p.idxmax(axis=1)).value_counts().to_dict()
                say(f"  {m:5s} seed42 mi {p.loc[42].micro:.3f} ma {p.loc[42].macro:.3f} in {p.loc[42].integrated:.3f} | "
                    f"range mi {seed_range(p.micro)} ma {seed_range(p.macro)} in {seed_range(p.integrated)} | "
                    f"{'highest' if m == 'thr' else 'lowest'} {best}")
            for m in ["useful", "useful_f1"]:
                p = P[m]
                say(f"  {m:9s} >0 in seeds: mi {(p.micro > 0).sum()}/5 ma {(p.macro > 0).sum()}/5 in {(p.integrated > 0).sum()}/5 "
                    f"| range mi {seed_range(p.micro)} ma {seed_range(p.macro)} in {seed_range(p.integrated)}")
            if wname == "2011-12" and alpha == 0.8:
                th = P["thr"]
                say(f"  cut-off order micro>macro>integrated in {((th.micro > th.macro) & (th.macro > th.integrated)).sum()}/5 seeds")

# per-model check at alpha 0.8, 2011-12 (for the 5.1 sentences)
say("\n--- per model, alpha 0.8, 2011-2012: seeds (of 5) where micro has the lowest loss / config below always alarm ---")
b8 = B[(B.window == "2011-12") & (B.alpha == 0.8)]
for spec in SPECS:
    d = b8[b8.spec == spec].pivot_table(index=["model", "seed"], columns="config", values="L")
    low = (d.idxmin(axis=1) == "micro").groupby("model").sum()
    below = (d < 0.2).groupby("model").sum()
    say(f"{spec}: micro lowest {low.to_dict()}")
    say(f"{'':8s}below 0.200 {below.to_dict()}")
    aa = b8[b8.spec == spec].groupby(["model", "config"]).all_alarm.mean().unstack()
    say(f"{'':8s}share of fits alarming on every bank: " + "; ".join(f"{m}: " + ", ".join(f"{c} {aa.loc[m, c]:.2f}" for c in CONFIGS) for m in aa.index if aa.loc[m].max() > 0))

# Table 2 candidate (b): seed 42, baseline, both lags, 2011-12, alpha 0.8
say("\n--- Table 2 candidate (b): seed 42, baseline, alpha 0.8, 2011-2012, six-model means ---")
for spec in ["base_l1", "base_l2"]:
    d = Bm[(Bm.window == "2011-12") & (Bm.spec == spec) & (Bm.alpha == 0.8) & (Bm.seed == 42)].set_index("config")
    for c in ["micro", "macro", "integrated"]:
        say(f"{spec} {c:10s} MR {d.loc[c, 'mr']:.3f} FAR {d.loc[c, 'far']:.3f} L0.8 {d.loc[c, 'L']:.3f} cut-off {d.loc[c, 'thr']:.3f}")
say("always alarm: MR 0, FAR 1, L0.8 0.200")
supp_t2 = B[(B.window == "2011-12") & (B.alpha == 0.8) & (B.seed == 42) & (B.spec.isin(["base_l1", "base_l2"]))].pivot_table(
    index="model", columns=["spec", "config"], values=["mr", "far", "L"])

# ============================ C. country-year scoring ============================
say("\n" + "=" * 100)
say("C. COUNTRY-YEAR SCORING, COUNTRY MODEL, REGION RULE, BOOTSTRAP")
say("=" * 100)


def panel_index(kind):
    """Read only: the v2 panel me_merged_<kind>. Raises if it is missing (the panel index copies in outputs/tables are
    stale copies of the old repository's files and are never used)."""
    panel = MAIN / f"data/engineered/parquet_saves/me_merged_{kind}.parquet"
    if not panel.exists():
        raise FileNotFoundError(f"v2 panel {panel} is missing; refusing to fall back to a stale panel index")
    return pd.read_parquet(panel, columns=["country_iso", "year"])


cy_scores, cy_labels, cty_model = {}, {}, {}
CHECKED = set()
for seed, repo in SEEDS.items():
    for spec, (nb, panel, lag, gran) in SPECS.items():
        ps = pickle.load(open(repo / f"outputs/results/{nb}/proba_store_final.pkl", "rb"))
        df = panel_index(panel)
        for yr in [2010, 2011, 2012]:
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
        if gran:
            gs = pickle.load(open(repo / f"outputs/results/{gran}/proba_store_final.pkl", "rb"))
            for (mdl, cfg, yr, var), (y, p) in gs.items():
                if var == "macro_standalone":  # the store also holds onset-excluded (rt1) fits
                    cty_model[(seed, spec, mdl, int(yr))] = auc(y, p)

rows = []
for (seed, spec, mdl, cfg, yr), s in cy_scores.items():
    y = cy_labels[(spec, yr)]
    w = y.index.isin(WEST)
    rows.append(dict(seed=seed, spec=spec, model=mdl, config=cfg, year=yr, auroc=auc(y, s.to_numpy()),
                     west=auc(y[w], s[w].to_numpy()), cee=auc(y[~w], s[~w].to_numpy())))
C = pd.DataFrame(rows)
C.to_csv(v2paths.out("window2011", "C_countryyear_per_model_year.csv"), index=False)
for wname, yrs in WINDOWS.items():
    say(f"\n--- window {wname} ---")
    c = C[C.year.isin(yrs)]
    pm = c.groupby(["seed", "spec", "config", "model"]).agg(n=("year", "nunique"), auroc=("auroc", "mean"),
                                                            west=("west", "mean"), cee=("cee", "mean"))
    pm = pm[pm.n == len(yrs)]
    for label, t in [("six", pm), ("noLR", pm.drop(index="logistic_regression", level="model"))]:
        s = t.groupby(["seed", "spec", "config"])[["auroc", "west", "cee"]].mean()
        for spec in SPECS:
            if spec not in s.index.get_level_values("spec"):
                continue
            pv = s.xs(spec, level="spec")["auroc"].unstack("config")[CONFIGS]
            ok = ((pv.micro > pv.integrated) & (pv.integrated > pv.macro)).sum()
            say(f"{label:4s} {spec}: seed42 mi {pv.loc[42].micro:.3f} ma {pv.loc[42].macro:.3f} in {pv.loc[42].integrated:.3f} | "
                f"range mi {seed_range(pv.micro)} ma {seed_range(pv.macro)} in {seed_range(pv.integrated)} | "
                f"mi>in>ma {ok}/5, micro first {(pv.idxmax(axis=1) == 'micro').sum()}/5")
            if label == "six":
                wv = s.xs(spec, level="spec")[["west", "cee"]].unstack("config")
                say(f"{'':10s}micro within West {seed_range(wv[('west', 'micro')])}, within CEE {seed_range(wv[('cee', 'micro')])}")
    # region rule and country model
    reg = []
    for yr in yrs:
        y = cy_labels[("base_l1", yr)]
        reg.append(auc(y, y.index.isin(WEST).astype(int)))
    say(f"region rule (base panel) per year {[round(v, 3) for v in reg]}, mean {np.mean(reg):.3f}")
    for spec in ["base_l1", "ext_l1"]:
        cm = pd.Series({(s_, m): np.mean([cty_model[(s_, spec, m, yr)] for yr in yrs]) for (s_, sp, m, yr) in cty_model if sp == spec})
        six_cm = cm.groupby(level=0).mean()
        nolr_cm = cm.drop(index="logistic_regression", level=1).groupby(level=0).mean()
        say(f"country-level macro model {spec}: six seed42 {six_cm.loc[42]:.3f} range {seed_range(six_cm)} | without LR range {seed_range(nolr_cm)}")

# bootstrap on 2011-12 (same draw in both years), six-model mean, paired differences
say("\n--- country-cluster bootstrap, 2011-2012, 2000 draws: seeds (of 5) whose 95% interval excludes zero ---")
rng = np.random.default_rng(42)


def boot_auc(y, s, D):
    yy, ss = y[D], s[D]
    pos, neg = (yy == 1), (yy == 0)
    gt = (ss[:, :, None] > ss[:, None, :]) + 0.5 * (ss[:, :, None] == ss[:, None, :])
    num = (gt * pos[:, :, None] * neg[:, None, :]).sum(axis=(1, 2))
    den = pos.sum(1) * neg.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan)


ci_rows = []
yrs = [2011, 2012]
for spec in SPECS:
    countries = sorted(set().union(*[set(cy_labels[(spec, yr)].index) for yr in yrs]))
    D = rng.integers(0, len(countries), size=(N_BOOT, len(countries)))
    for seed in SEEDS:
        point, boots = {}, {}
        for cfg in CONFIGS:
            vals = np.full((N_BOOT, len(MODELS), len(yrs)), np.nan)
            pt = np.full((len(MODELS), len(yrs)), np.nan)
            for j, mdl in enumerate(MODELS):
                for t, yr in enumerate(yrs):
                    y = cy_labels[(spec, yr)].reindex(countries).to_numpy()
                    s = cy_scores[(seed, spec, mdl, cfg, yr)].reindex(countries).to_numpy()
                    ok = ~np.isnan(y)
                    pt[j, t] = auc(y[ok], s[ok])
                    vals[:, j, t] = boot_auc(y, s, D)
            point[cfg] = np.nanmean(pt)
            boots[cfg] = np.nanmean(np.nanmean(vals, axis=2), axis=1)
        for a, b_ in [("micro", "integrated"), ("micro", "macro"), ("integrated", "macro")]:
            d = boots[a] - boots[b_]
            lo, hi = np.nanpercentile(d, [2.5, 97.5])
            ci_rows.append(dict(spec=spec, seed=seed, diff=f"{a} - {b_}", point=point[a] - point[b_], lo=lo, hi=hi,
                                excludes_zero=(lo > 0) or (hi < 0)))
ci = pd.DataFrame(ci_rows)
for spec in SPECS:
    d = ci[ci.spec == spec]
    parts = []
    for diff, g in d.groupby("diff", sort=False):
        g42 = g[g.seed == 42].iloc[0]
        parts.append(f"{diff}: {g.excludes_zero.sum()}/5 (seed42 {g42.point:.3f} [{g42.lo:.3f}, {g42.hi:.3f}])")
    say(f"{spec}: " + " | ".join(parts))

with pd.ExcelWriter(v2paths.out("window2011", "fb06_window_2011.xlsx")) as xl:
    six.to_excel(xl, sheet_name="A_six_model_means", index=False)
    five.to_excel(xl, sheet_name="A_without_LR", index=False)
    t1p.round(4).to_excel(xl, sheet_name="Table1_seed42_2011_12")
    Bm.to_excel(xl, sheet_name="B_threshold_means", index=False)
    supp_t2.round(4).to_excel(xl, sheet_name="SuppT2_per_model_seed42")
    ci.to_excel(xl, sheet_name="C_bootstrap_2011_12", index=False)
v2paths.out("window2011", "fb06_window_2011.txt").write_text("\n".join(lines), encoding="utf8")
print("\n".join(lines))
