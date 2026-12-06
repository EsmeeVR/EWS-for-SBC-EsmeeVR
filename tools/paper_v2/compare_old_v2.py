"""Old-vs-v2 comparison report (Task 5 of spec 2026-12-06-v2-downstream).

For every number or claim the IJF paper takes from the feedback-round analyses, this script puts the old value (pre-v2
data) next to the v2 value and gives a verdict:
  HOLDS   = same number to the paper's precision, or the same claim
  CHANGES = the claim survives, the number differs
  BREAKS  = the claim is no longer true

Sources of the claims: FB/09_loss_rule_claim_check.md, FB/10_window_2011_claim_check.md,
FB/19_equal_countryyear_weights.md (and scripts/fb12_eqw_2011.py, which moved it to 2011-2012),
FB/20_section53_claim_check_2011.md, the docstring of FB/scripts/fb15_granularity.py, and the guardrail list in the
task brief.

Old values are recomputed from the old outputs with the same function that computes the v2 value, and every old value
quoted in the claim-check notes is asserted against the recomputed one, so a mismatch stops the script:
  old feedback outputs  FB/outputs/            (read-only)
  old eqw scores        HOME/thesis-ews-eqw/outputs/eqweight/eqw_scores.xlsx
  old pre-crisis        MAIN/outputs/precrisis_pre_v2/evaluation_lag1.xlsx (moved-aside old copy)
  old main pipeline     MAIN/outputs/compare/v2-five-seed-2011-12.csv (columns "old")
v2 values:
  FB/outputs/v2/ (fb02, fb06 = window2011, fb07, fb08, fb15, fb19, fb21), MAIN/outputs/eqweight/eqw_scores.xlsx,
  MAIN/outputs/precrisis/evaluation_lag1.xlsx, MAIN/outputs/compare/v2-five-seed-2011-12.csv, and for the bank-year
  persistence benchmark (not rerun by any v2 script) a direct read of the v2 trees: crisis panel, me_merged panels,
  proba_store_final.pkl labels and results_{nb}_final.xlsx (no model is fitted).

Read-only everywhere; writes only FB/outputs/v2/REPORT_v2_downstream.md (through out()).

    py -3.12 tools/paper_v2/compare_old_v2.py
"""
import hashlib
import pickle
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v2paths  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")

HOME, SEEDS, MAIN, FB, OUT = v2paths.HOME, v2paths.SEEDS, v2paths.MAIN, v2paths.FB, v2paths.OUT
out = v2paths.out
OLD = FB / "outputs"                                   # old feedback outputs (read-only)
OLD_TREE = HOME / ("thesis-ews-" + "final")            # old seed-42 repository, only hashed for the stale-file list
OLD_EQW = HOME / "thesis-ews-eqw" / "outputs" / "eqweight" / "eqw_scores.xlsx"
MODELS = ["logistic_regression", "decision_tree", "random_forest", "xgboost", "lightgbm", "mlp"]
CONFIGS = ["micro", "macro", "integrated"]
AB = {"micro": "mi", "macro": "ma", "integrated": "in"}
SEED_ORDER = [42, 7, 13, 27, 99]

ROWS = []          # one dict per claim


def rel(p):
    """Path for the report, relative to FB or HOME where possible."""
    p = Path(p)
    for root, tag in ((FB, "FB"), (HOME, "~")):
        try:
            return f"{tag}/" + p.relative_to(root).as_posix()
        except ValueError:
            pass
    return p.as_posix()


def add(section, claim, where, old, v2_42, v2_5, verdict, source, note=""):
    assert verdict in ("HOLDS", "CHANGES", "BREAKS", "NOT FOUND"), verdict
    ROWS.append(dict(section=section, claim=claim, where=where, old=old, v2_42=v2_42, v2_5=v2_5,
                     verdict=verdict, source=source, note=note))


def f3(x):
    return f"{x:.3f}"


def rng(s):
    return f"{s.min():.3f}-{s.max():.3f}"


def num_verdict(old_vals, new_vals, fmt=f3):
    """HOLDS if every value is the same at the paper's precision, else CHANGES."""
    return "HOLDS" if [fmt(v) for v in old_vals] == [fmt(v) for v in new_vals] else "CHANGES"


def check(stated, computed, what, tol=0.0005):
    """Assert an old value quoted in a claim-check note equals the value recomputed from the old outputs."""
    assert abs(stated - computed) <= tol, f"old value mismatch for {what}: note {stated}, recomputed {computed}"


# ---------------------------------------------------------------------------------------------- loaders
def fb06_sheet(base, sheet):
    return pd.read_excel(base / "window2011" / "fb06_window_2011.xlsx", sheet_name=sheet)


def bank_means(base, spec, window="2011-12", variant="baseline_t1", lr=True, metric="auroc"):
    """seed x config six-model (or five-model without LR) mean, from fb06 sheet A."""
    a = fb06_sheet(base, "A_six_model_means" if lr else "A_without_LR")
    a = a[(a.window == window) & (a.spec == spec) & (a.variant == variant)]
    return a.pivot(index="seed", columns="config", values=metric)[CONFIGS]


def country_means(base, spec, years=(2011, 2012), lr=True):
    """seed x config country-year AUROC: per model mean over the test years, then mean over the models (fb06 C)."""
    c = pd.read_csv(base / "window2011" / "C_countryyear_per_model_year.csv")
    models = MODELS if lr else MODELS[1:]
    c = c[(c.spec == spec) & c.year.isin(years) & c.model.isin(models) & c.config.isin(CONFIGS)]
    return c.groupby(["seed", "config", "model"]).auroc.mean().groupby(["seed", "config"]).mean().unstack()[CONFIGS]


def bankyear_per_model(base, spec, window="2011-12"):
    a = pd.read_csv(base / "window2011" / "A_bankyear_per_model.csv")
    a = a[(a.window == window) & (a.spec == spec) & (a.variant == "baseline_t1") & a.model.isin(MODELS)
          & a.config.isin(CONFIGS)]
    return a.groupby(["seed", "config"]).auroc.mean().unstack()[CONFIGS]


def orders(m):
    """seed -> 'mi > in > ma' strings."""
    return m.apply(lambda r: " > ".join(AB[c] for c in r.sort_values(ascending=False).index), axis=1)


def count(m, pattern):
    return int((orders(m) == pattern).sum())


def first_count(m, cfg="micro"):
    return int((m.idxmax(axis=1) == cfg).sum())


def last_count(m, cfg="micro"):
    return int((m.idxmin(axis=1) == cfg).sum())


def order_summary(m):
    o = orders(m).value_counts()
    return "; ".join(f"{k} {v}/5" for k, v in o.items())


def thresholds(base, spec, alpha=0.8, window="2011-12"):
    b = fb06_sheet(base, "B_threshold_means")
    return b[(b.window == window) & (b.spec == spec) & np.isclose(b.alpha, alpha)]


def tval(b, col, seed=None):
    """config -> value (seed given) or seed x config frame."""
    p = b.pivot(index="seed", columns="config", values=col)[CONFIGS]
    return p.loc[seed] if seed is not None else p


def lowest(b, col):
    p = tval(b, col)
    return p.idxmin(axis=1).value_counts().to_dict()


def boot(base):
    return fb06_sheet(base, "C_bootstrap_2011_12")


def fb07(base, sheet):
    return pd.read_excel(base / "fb07" / "fb07_open_checks.xlsx", sheet_name=sheet)


def fb19(base, sheet):
    return pd.read_excel(base / "fb19" / "fb19_attribution.xlsx", sheet_name=sheet)


def fb21(base):
    return pd.read_csv(base / "fb21_direction_2011-12.csv")


def top3(base, nb="11a", window="2011-12"):
    r = fb19(base, "micro_config_ranks")
    r = r[(r.nb == nb) & (r.window == window)].set_index("seed")
    return {s: [r.loc[s, f"rank{i}"].split()[0] for i in (1, 2, 3)] for s in r.index}


def coverage(base):
    """Mean lag-1 coverage over balance-sheet years 2009-2011 per country; median over countries (all / crisis / non)."""
    crisis = {"AT", "BE", "DE", "DK", "ES", "FR", "GR", "HU", "IE", "IT", "LU", "LV", "NL", "PT", "SI", "SE"}
    lo = pd.read_excel(base / "fb08" / "fb08_orbis_coverage.xlsx", sheet_name="lag1_coverage_long")
    s = lo[lo.year.between(2009, 2011)].groupby("country_iso").coverage_all.mean().dropna()
    return s, s.median(), s[s.index.isin(crisis)].median(), s[~s.index.isin(crisis)].median()


def eqw_2011(path):
    """fb12 method: per-year country-year AUROC filtered to 2011-2012, mean per model, then over the six models."""
    r = pd.read_excel(path, sheet_name="per_year")
    r = r[r.year.isin([2011, 2012]) & r.model.isin(MODELS)]
    pm = r.groupby(["nb", "seed", "run", "config", "model"]).per_country.mean()
    assert (pm.groupby(["nb", "seed", "run", "config"]).size() == 6).all()
    return pm.groupby(["nb", "seed", "run", "config"]).mean().unstack("config")[CONFIGS]


def eqw_2010(path, sheet="all_six"):
    """Five-seed means 2010-2012 as in 19_*.md (country-years, per_country column)."""
    r = pd.read_excel(path, sheet_name=sheet).ffill()
    return r.groupby(["nb", "run", "config"]).per_country.mean().unstack("config")[CONFIGS]


def precrisis(path):
    return (pd.read_excel(path, sheet_name="rules"), pd.read_excel(path, sheet_name="per_seed_year"))


# ---------------------------------------------------------------------------------------------- persistence (bank-year)
def v2_persistence():
    """fb09 method on the v2 trees: every bank-year gets its country's crisis label in t - lag."""
    lab = pd.read_parquet(MAIN / "data/crisis/clean/parquet_saves/crisis_panel.parquet")
    lab = lab.set_index(["country_iso3", "year"])["crisis"]
    pers = []
    for lag, nb, kind, years in ((1, "11a", "base", [2010, 2011, 2012]), (2, "11c", "base_lag2", [2011, 2012])):
        with open(MAIN / f"outputs/results/{nb}/proba_store_final.pkl", "rb") as fh:
            ps = pickle.load(fh)
        df = pd.read_parquet(MAIN / f"data/engineered/parquet_saves/me_merged_{kind}.parquet", columns=["country_iso", "year"])
        for yr in years:
            c = df.loc[df.year == yr, "country_iso"].to_numpy()
            y = np.asarray(ps[("logistic_regression", "micro", yr, "baseline_t1")][0])
            assert len(c) == len(y)
            v2paths.check_test_rows(MAIN, nb, yr, c)  # row alignment against the seed-42 tree's test_ids
            s = lab.reindex(pd.MultiIndex.from_arrays([c, [yr - lag] * len(c)])).to_numpy().astype(float)
            assert not np.isnan(s).any()
            assert (lab.reindex(pd.MultiIndex.from_arrays([c, [yr] * len(c)])).to_numpy() == y).all()
            pers.append({"lag": lag, "year": yr, "bank_years": len(y), "crisis_share": float(np.mean(y)),
                         "auroc_bankyear": roc_auc_score(y, s), "auprc_bankyear": average_precision_score(y, s)})
    pers = pd.DataFrame(pers)
    rows = []
    for seed, repo in SEEDS.items():
        for lag, nb in ((1, "11a"), (2, "11c")):
            r = pd.read_excel(repo / f"outputs/results/{nb}/results_{nb}_final.xlsx", sheet_name="all_results")
            r = r[(r.variant == "baseline_t1") & r.model.isin(MODELS) & r.dataset.isin(CONFIGS)]
            for (cfg, yr), g in r.groupby(["dataset", "test_year"]):
                assert g.model.nunique() == 6
                rows.append({"seed": seed, "lag": lag, "year": yr, "config": cfg, "auroc_six": g.auroc.mean()})
    return pers, pd.DataFrame(rows)


def old_persistence():
    x = pd.read_excel(OLD / "fb09" / "fb09_section51.xlsx", sheet_name=None)
    return x["persistence_per_year"], x["models_vs_persistence_year"]


# ============================================================================================== claims
def guardrails_main():
    sec = "A. Main results (5.1), bank-year, 2011-2012"
    src_v2 = rel(OUT / "window2011/fb06_window_2011.xlsx") + " (A_six_model_means); five-seed mean: " + \
        rel(MAIN / "outputs/compare/v2-five-seed-2011-12.csv")
    src_old = rel(OLD / "window2011/fb06_window_2011.xlsx")
    cmp5 = pd.read_csv(MAIN / "outputs/compare/v2-five-seed-2011-12.csv")
    cmp5 = cmp5[cmp5.variant == "baseline_t1"].set_index("spec")
    stated = {"base_l1": (0.853, 0.783, 0.733), "base_l2": (0.747, 0.689, 0.663)}
    for spec, nb, lag in (("base_l1", "11a", 1), ("base_l2", "11c", 2)):
        o, n = bank_means(OLD, spec), bank_means(OUT, spec)
        for c, v in zip(("micro", "integrated", "macro"), stated[spec]):
            check(v, o.loc[42, c], f"{spec} {c}")
        # the five-seed csv must agree with fb06 (both are means of the same per-seed values)
        for c, k in (("micro", "mi"), ("macro", "ma"), ("integrated", "in")):
            assert abs(cmp5.loc[nb, f"{k} new"] - n[c].mean()) < 0.0011, (nb, c)
            assert abs(cmp5.loc[nb, f"{k} old"] - o[c].mean()) < 0.0011, (nb, c)
        old_s = " / ".join(f3(o.loc[42, c]) for c in ("micro", "integrated", "macro"))
        new_s = " / ".join(f3(n.loc[42, c]) for c in ("micro", "integrated", "macro"))
        old5 = " / ".join(f3(o[c].mean()) for c in ("micro", "integrated", "macro"))
        new5 = " / ".join(f3(n[c].mean()) for c in ("micro", "integrated", "macro"))
        add(sec, f"Lag {lag} baseline: six-model mean AUROC micro / integrated / macro",
            "5.1, Table 1", f"{old_s} (five-seed mean {old5})", new_s, new5,
            num_verdict([o.loc[42, c] for c in CONFIGS], [n.loc[42, c] for c in CONFIGS]),
            f"old {src_old}; v2 {src_v2}")
        oc, nc = count(o, "mi > in > ma"), count(n, "mi > in > ma")
        add(sec, f"Lag {lag} baseline: ordering micro > integrated > macro in every seed",
            "5.1", f"{oc}/5", orders(n).loc[42], f"{nc}/5 ({order_summary(n)})",
            "HOLDS" if nc == 5 else "BREAKS", f"old {src_old}; v2 {src_v2}",
            "" if nc == 5 else f"Micro first in {first_count(n)}/5 seeds; integrated above macro in "
            f"{int((n.integrated > n.macro).sum())}/5 (old {int((o.integrated > o.macro).sum())}/5).")
        add(sec, f"Lag {lag} baseline: micro first in every seed", "5.1", f"{first_count(o)}/5",
            "micro first" if n.loc[42].idxmax() == "micro" else n.loc[42].idxmax(), f"{first_count(n)}/5",
            "HOLDS" if first_count(n) == 5 else "BREAKS", f"v2 {src_v2}")

    # AUPRC seed 42 (Table 1)
    for spec, lag, st in (("base_l1", 1, (0.711, 0.678, 0.669)), ("base_l2", 2, (0.550, 0.535, 0.533))):
        o, n = bank_means(OLD, spec, metric="auprc"), bank_means(OUT, spec, metric="auprc")
        for c, v in zip(CONFIGS, st):
            check(v, o.loc[42, c], f"auprc {spec} {c}")
        add(sec, f"Lag {lag} baseline: six-model mean AUPRC micro / macro / integrated", "5.1, Table 1",
            " / ".join(f3(o.loc[42, c]) for c in CONFIGS), " / ".join(f3(n.loc[42, c]) for c in CONFIGS),
            " / ".join(rng(n[c]) for c in CONFIGS),
            num_verdict([o.loc[42, c] for c in CONFIGS], [n.loc[42, c] for c in CONFIGS]),
            f"v2 {rel(OUT / 'window2011/fb06_window_2011.xlsx')} (A_six_model_means, auprc)",
            f"Integrated last on AUPRC: old {last_count(o, 'integrated')}/5, v2 {last_count(n, 'integrated')}/5 seeds.")

    # LR without dummies (Table 1 last row, 5.1 text)
    a_old = pd.read_csv(OLD / "window2011/A_bankyear_per_model.csv")
    a_new = pd.read_csv(OUT / "window2011/A_bankyear_per_model.csv")

    def lrnd(a, spec):
        x = a[(a.window == "2011-12") & (a.spec == spec) & (a.variant == "baseline_t1") & (a.model == "lr_no_dummies")]
        return x.pivot(index="seed", columns="config", values="auroc")[CONFIGS]
    for spec, lag, st in (("base_l1", 1, (0.646, 0.482, 0.608)), ("base_l2", 2, (0.523, 0.607, 0.620))):
        o, n = lrnd(a_old, spec), lrnd(a_new, spec)
        for c, v in zip(CONFIGS, st):
            check(v, o.loc[42, c], f"lr_no_dummies {spec} {c}")
        if lag == 1:
            claim = "LR without dummies, lag 1: micro / macro / integrated; macro LR below chance"
            ok = n.loc[42, "macro"] < 0.5 and (n["macro"] < 0.5).all()
        else:
            claim = "LR without dummies, lag 2: micro / macro / integrated; micro LR falls furthest, below the other two"
            ok = n.loc[42].idxmin() == "micro"
        v = num_verdict([o.loc[42, c] for c in CONFIGS], [n.loc[42, c] for c in CONFIGS])
        add(sec, claim, "5.1 text, Table 1 last row", " / ".join(f3(o.loc[42, c]) for c in CONFIGS),
            " / ".join(f3(n.loc[42, c]) for c in CONFIGS), " / ".join(rng(n[c]) for c in CONFIGS),
            v if ok else "BREAKS", f"v2 {rel(OUT / 'window2011/A_bankyear_per_model.csv')} (model lr_no_dummies)")

    # ordering without LR
    for spec, lag in (("base_l1", 1), ("base_l2", 2)):
        o, n = bank_means(OLD, spec, lr=False), bank_means(OUT, spec, lr=False)
        if lag == 1:
            oc, nc = count(o, "mi > in > ma"), count(n, "mi > in > ma")
            add(sec, "Lag 1: the ordering stays the same in every seed when LR is left out", "5.1 text",
                f"{oc}/5", orders(n).loc[42], f"{nc}/5 ({order_summary(n)})",
                "HOLDS" if nc == 5 else "BREAKS", f"v2 {rel(OUT / 'window2011/fb06_window_2011.xlsx')} (A_without_LR)",
                f"Micro first without LR: old {first_count(o)}/5, v2 {first_count(n)}/5.")
        else:
            add(sec, "Lag 2: micro still first without LR in four of the five seeds", "5.1 text",
                f"{first_count(o)}/5", "micro first" if n.loc[42].idxmax() == "micro" else n.loc[42].idxmax(),
                f"{first_count(n)}/5", "HOLDS" if first_count(n) == first_count(o) else "CHANGES",
                f"v2 {rel(OUT / 'window2011/fb06_window_2011.xlsx')} (A_without_LR)",
                "Claim survives in a stronger form (micro first in every seed)." if first_count(n) == 5 else "")

    # extended set, onset excluded (5.3 robustness, 10_*.md)
    o, n = bank_means(OLD, "ext_l1"), bank_means(OUT, "ext_l1")
    add(sec, "Extended set, lag 1: micro last (0.811), integrated and macro 0.866 / 0.857", "5.3 robustness",
        f"{f3(o.loc[42, 'micro'])} / {f3(o.loc[42, 'integrated'])} / {f3(o.loc[42, 'macro'])}; micro last {last_count(o)}/5",
        f"{f3(n.loc[42, 'micro'])} / {f3(n.loc[42, 'integrated'])} / {f3(n.loc[42, 'macro'])}",
        f"micro last {last_count(n)}/5; integrated > macro {int((n.integrated > n.macro).sum())}/5 (old {int((o.integrated > o.macro).sum())}/5)",
        ("CHANGES" if last_count(n) == 5 else "BREAKS"), f"v2 {rel(OUT / 'window2011/fb06_window_2011.xlsx')}")
    o, n = bank_means(OLD, "ext_l2"), bank_means(OUT, "ext_l2")
    add(sec, "Extended set, lag 2: no consistent best configuration", "5.3 / 5.1 longer horizon",
        f"micro first {first_count(o)}/5 ({order_summary(o)})", orders(n).loc[42],
        f"micro first {first_count(n)}/5 ({order_summary(n)})",
        "HOLDS" if first_count(n) < 5 and (n.idxmax(axis=1).nunique() > 1 or first_count(n) == 0) else "BREAKS",
        f"v2 {rel(OUT / 'window2011/fb06_window_2011.xlsx')}",
        "In v2 micro is first in every seed at extended lag 2, so 'no consistent best' no longer describes it."
        if first_count(n) == 5 else "")
    ok_all, old_txt, new_txt = True, [], []
    for spec in ("base_l1", "ext_l1", "base_l2", "ext_l2"):
        o, n = bank_means(OLD, spec, variant="rt1"), bank_means(OUT, spec, variant="rt1")
        old_txt.append(f"{spec} {first_count(o, 'integrated')}/5")
        new_txt.append(f"{spec} {first_count(n, 'integrated')}/5")
        ok_all &= first_count(n, "integrated") == 5
    add(sec, "Onset excluded: integrated first in all four specifications and every seed", "5.3 robustness",
        "integrated first " + ", ".join(old_txt), "", "integrated first " + ", ".join(new_txt),
        "HOLDS" if ok_all else "BREAKS", f"v2 {rel(OUT / 'window2011/fb06_window_2011.xlsx')} (variant rt1)",
        "v2 orderings: see fb06_window_2011.txt, section 'variant rt1'.")


def guardrails_persistence():
    sec = "B. Persistence benchmark (5.1)"
    po, mo = old_persistence()
    pn, mn = v2_persistence()
    src = "v2 computed here from the v2 trees (crisis panel, me_merged panels, proba_store labels, results_11a/11c_final.xlsx)"
    po = po.set_index(["lag", "year"]).auroc_bankyear
    pn = pn.set_index(["lag", "year"]).auroc_bankyear
    check(1.0, po.loc[(1, 2011)], "persistence lag1 2011")
    check(0.616, po.loc[(2, 2011)], "persistence lag2 2011")
    check(0.618, po.loc[(1, 2010)], "persistence lag1 2010")
    add(sec, "Persistence benchmark (bank-year) is 1.000 at lag 1 in 2011 and 2012", "5.1, Panel note",
        f"{f3(po.loc[(1, 2011)])} / {f3(po.loc[(1, 2012)])}", f"{f3(pn.loc[(1, 2011)])} / {f3(pn.loc[(1, 2012)])}",
        "label-only (same in every seed)",
        num_verdict([po.loc[(1, 2011)], po.loc[(1, 2012)]], [pn.loc[(1, 2011)], pn.loc[(1, 2012)]]), src)
    cyo = pd.read_excel(OLD / "fb02_persistence_and_cis.xlsx", sheet_name="persistence").set_index(["spec", "year"])
    cyn = pd.read_excel(OUT / "fb02_persistence_and_cis.xlsx", sheet_name="persistence").set_index(["spec", "year"])
    cy_same = cyo.index.equals(cyn.index) and np.allclose(cyo.persistence_auroc, cyn.persistence_auroc)
    cy_txt = lambda c: ", ".join(f"{s.split(' (')[0].replace('Baseline ', 'base ').replace('Extended ', 'ext ')} {y} "
                                 f"{c.loc[(s, y), 'persistence_auroc']:.3f}" for s, y in c.index if s.startswith("Baseline"))
    add(sec, "Persistence benchmark at lag 2 in 2011 (bank-year AUROC)", "5.1",
        f3(po.loc[(2, 2011)]), f3(pn.loc[(2, 2011)]), "label-only (same in every seed)",
        num_verdict([po.loc[(2, 2011)]], [pn.loc[(2, 2011)]]), src,
        f"Country-year persistence AUROC ({rel(OUT / 'fb02_persistence_and_cis.xlsx')}, sheet persistence): "
        f"v2 {cy_txt(cyn)}; " + ("equal to old in every spec and year." if cy_same else f"old {cy_txt(cyo)}."))

    def beats(m, p, lag, year):
        x = m[(m.lag == lag) & (m.year == year)].pivot(index="seed", columns="config", values="auroc_six")[CONFIGS]
        return x, int((x.gt(p.loc[(lag, year)]).all(axis=1)).sum())
    xo, co = beats(mo, po, 2, 2011)
    xn, cn = beats(mn, pn, 2, 2011)
    add(sec, "Lag 2, 2011: all three configurations beat persistence, in every seed (only beatable year)", "5.1",
        f"{co}/5 seeds; six-model means min {' / '.join(f3(xo[c].min()) for c in CONFIGS)} vs {f3(po.loc[(2, 2011)])}",
        " / ".join(f3(xn.loc[42, c]) for c in CONFIGS),
        f"{cn}/5 seeds; min {' / '.join(f3(xn[c].min()) for c in CONFIGS)} vs {f3(pn.loc[(2, 2011)])}",
        "HOLDS" if cn == 5 else "BREAKS", src)
    yo = mo[(mo.lag == 1) & (mo.year == 2010)].pivot(index="seed", columns="config", values="auroc_six")[CONFIGS]
    yn = mn[(mn.lag == 1) & (mn.year == 2010)].pivot(index="seed", columns="config", values="auroc_six")[CONFIGS]
    bo = int(yo.lt(po.loc[(1, 2010)]).all(axis=1).sum())
    bn = int(yn.lt(pn.loc[(1, 2010)]).all(axis=1).sum())
    add(sec, "Lag 1, 2010: the benchmark (0.618) is ahead of every configuration", "5.1",
        f"{bo}/5 seeds; max six-model mean {f3(yo.max().max())}", " / ".join(f3(yn.loc[42, c]) for c in CONFIGS),
        f"{bn}/5 seeds; benchmark {f3(pn.loc[(1, 2010)])}, max six-model mean {f3(yn.max().max())}",
        "HOLDS" if bn == 5 and f3(pn.loc[(1, 2010)]) == "0.618" else ("CHANGES" if bn == 5 else "BREAKS"), src)


def guardrails_loss():
    sec = "C. Thresholds and the loss rule (5.1, Table 2), alpha 0.8, 2011-2012"
    src = f"v2 {rel(OUT / 'window2011/fb06_window_2011.xlsx')} (B_threshold_means)"
    stated = {"base_l1": {"micro": (0.023, 0.689, 0.156, 0.202), "macro": (0.191, 0.625, 0.278, 0.165),
                          "integrated": (0.202, 0.634, 0.289, 0.111)},
              "base_l2": {"micro": (0.049, 0.746, 0.188, 0.181), "macro": (0.128, 0.770, 0.256, 0.075),
                          "integrated": (0.072, 0.793, 0.216, 0.092)}}
    for spec, lag in (("base_l1", 1), ("base_l2", 2)):
        bo, bn = thresholds(OLD, spec), thresholds(OUT, spec)
        for c in CONFIGS:
            for col, v in zip(("mr", "far", "L", "thr"), stated[spec][c]):
                check(v, tval(bo, col, 42)[c], f"T2 {spec} {c} {col}")
        for col, name in (("L", "Loss L0.8"), ("mr", "Miss rate"), ("far", "False alarm rate"), ("thr", "Cut-off")):
            o, n = tval(bo, col, 42), tval(bn, col, 42)
            add(sec, f"Table 2 lag {lag}: {name} micro / macro / integrated (seed 42)", "Table 2",
                " / ".join(f3(o[c]) for c in CONFIGS), " / ".join(f3(n[c]) for c in CONFIGS),
                " / ".join(rng(tval(bn, col)[c]) for c in CONFIGS),
                num_verdict(o.values, n.values), src)
        lo, ln = lowest(bo, "L"), lowest(bn, "L")
        add(sec, f"Lag {lag}: micro has the lowest loss in every seed", "5.1, Table 2 caption",
            f"micro {lo.get('micro', 0)}/5", tval(bn, "L", 42).idxmin(), f"micro {ln.get('micro', 0)}/5",
            "HOLDS" if ln.get("micro", 0) == 5 else "BREAKS", src)
        uo = tval(bo, "useful").gt(0).sum()
        un = tval(bn, "useful").gt(0).sum()
        ok = un["micro"] == 5 and un["macro"] == 0 and un["integrated"] == 0
        add(sec, f"Lag {lag}: micro is the only configuration below always alarm (L0.8 < 0.200), 5/5", "5.1, Table 2",
            "seeds below always alarm: " + ", ".join(f"{AB[c]} {uo[c]}/5" for c in CONFIGS),
            ", ".join(f"{AB[c]} L {f3(tval(bn, 'L', 42)[c])}" for c in CONFIGS),
            "seeds below always alarm: " + ", ".join(f"{AB[c]} {un[c]}/5" for c in CONFIGS),
            "HOLDS" if ok else "BREAKS", src,
            "" if ok else "Below always alarm in v2: " + "; ".join(
                f"{c} in seeds {', '.join(str(s) for s in tval(bn, 'L').index[tval(bn, 'L')[c] < 0.2])}"
                for c in ("macro", "integrated") if un[c] > 0) +
            f"; seed 42 macro L is {f3(tval(bn, 'L', 42)['macro'])}, integrated L {f3(tval(bn, 'L', 42)['integrated'])}.")
        fo, fn = lowest(bo, "far"), lowest(bn, "far")
        hm_o, hm_n = tval(bo, "mr").idxmax(axis=1).value_counts().to_dict(), tval(bn, "mr").idxmax(axis=1).value_counts().to_dict()
        mo_, mn_ = lowest(bo, "mr"), lowest(bn, "mr")
        if lag == 1:
            add(sec, "Lag 1: macro has the lowest false alarm rate in every seed", "5.1 (10_*.md: write per lag)",
                str(fo), tval(bn, "far", 42).idxmin(), str(fn), "HOLDS" if fn.get("macro", 0) == 5 else "BREAKS", src)
        else:
            add(sec, "Lag 2: micro has the lowest false alarm rate (4/5)", "5.1 (10_*.md: write per lag)",
                str(fo), tval(bn, "far", 42).idxmin(), str(fn),
                "HOLDS" if fn.get("micro", 0) == fo.get("micro", 0) else ("CHANGES" if fn.get("micro", 0) >= 3 else "BREAKS"), src)
        add(sec, f"Lag {lag}: micro has the lowest miss rate in every seed", "5.1",
            str(mo_), tval(bn, "mr", 42).idxmin(), str(mn_), "HOLDS" if mn_.get("micro", 0) == 5 else "BREAKS", src,
            f"Highest miss rate: old {hm_o}, v2 {hm_n}.")
        co = int((tval(bo, "thr").apply(lambda r: r.micro > r.macro > r.integrated, axis=1)).sum())
        cn = int((tval(bn, "thr").apply(lambda r: r.micro > r.macro > r.integrated, axis=1)).sum())
        ho, hn = int((tval(bo, "thr").idxmax(axis=1) == "micro").sum()), int((tval(bn, "thr").idxmax(axis=1) == "micro").sum())
        if lag == 1:
            add(sec, "Lag 1: cut-off order micro > macro > integrated in every seed", "5.1",
                f"{co}/5", " > ".join(AB[c] for c in tval(bn, 'thr', 42).sort_values(ascending=False).index),
                f"{cn}/5", "HOLDS" if cn == 5 else "BREAKS", src)
        add(sec, f"Lag {lag}: micro has the highest cut-off in every seed", "5.1",
            f"{ho}/5", tval(bn, "thr", 42).idxmax(), f"{hn}/5", "HOLDS" if hn == 5 else "BREAKS", src)
    # all four specs: micro lowest loss, F1 sensitivity, always alarm
    lo_o, lo_n, f_o, f_n = [], [], [], []
    ok_l, ok_f = True, True
    for spec in ("base_l1", "ext_l1", "base_l2", "ext_l2"):
        bo, bn = thresholds(OLD, spec), thresholds(OUT, spec)
        lo_o.append(f"{spec} {lowest(bo, 'L').get('micro', 0)}/5")
        lo_n.append(f"{spec} {lowest(bn, 'L').get('micro', 0)}/5")
        ok_l &= lowest(bn, "L").get("micro", 0) == 5
        f_o.append(f"{spec} {lowest(bo, 'L_f1').get('micro', 0)}/5")
        f_n.append(f"{spec} {lowest(bn, 'L_f1').get('micro', 0)}/5")
        ok_f &= lowest(bn, "L_f1").get("micro", 0) == 5
    add(sec, "Micro has the lowest loss at alpha 0.8 in every seed, all four specifications", "5.1, Table 2 caption",
        ", ".join(lo_o), "", ", ".join(lo_n), "HOLDS" if ok_l else "BREAKS", src)
    add(sec, "F1 sensitivity: micro has the lowest loss under the F1 rule, all four specifications", "5.1 / appendix",
        ", ".join(f_o), "", ", ".join(f_n), "HOLDS" if ok_f else "BREAKS", src)
    t_o, t_n = [], []
    for spec in ("base_l1", "ext_l1", "base_l2", "ext_l2"):
        bo, bn = thresholds(OLD, spec), thresholds(OUT, spec)
        t_o.append(f"{spec} {int(tval(bo, 'L_f1')['micro'].lt(0.2).sum())}/5")
        t_n.append(f"{spec} {int(tval(bn, 'L_f1')['micro'].lt(0.2).sum())}/5")
    add(sec, "F1 sensitivity: micro beats always alarm under F1 (baseline lag 1 1/5, extended lag 1 5/5, lag 2 0/5)",
        "5.1 / appendix", ", ".join(t_o), "", ", ".join(t_n), "HOLDS" if t_o == t_n else "CHANGES", src,
        "Claim that F1 thresholds rarely beat always alarm survives; the seed counts differ." if t_o != t_n else "")
    # six-model mean loss falls with alpha
    for base, tag in ((OLD, "old"), (OUT, "v2")):
        b = fb06_sheet(base, "B_threshold_means")
        b = b[b.window == "2011-12"].pivot_table(index=["spec", "seed", "config"], columns="alpha", values="L")
        falls = int(((b[0.7] > b[0.8]) & (b[0.8] > b[0.9])).sum())
        if tag == "old":
            fo, tot = falls, len(b)
        else:
            fn = falls
    add(sec, "Six-model mean loss falls as alpha rises 0.7 -> 0.8 -> 0.9 (all specs, seeds, configurations)",
        "appendix_loss caption", f"{fo}/{tot}", "", f"{fn}/{tot}", "HOLDS" if fn == tot else "BREAKS", src)
    pf_o = fb07(OLD, "2_loss_by_alpha")
    pf_n = fb07(OUT, "2_loss_by_alpha")

    def per_fit(p):
        p = p[p.window == "2011-12"]
        return ", ".join(f"{s} {int(g.falls_both.sum())}/{len(g)}" for s, g in p.groupby("spec"))

    def not_every(p):
        p = p[p.window == "2011-12"]
        return bool((p.groupby("spec").falls_both.sum() < p.groupby("spec").size()).any())
    ne_o, ne_n = not_every(pf_o), not_every(pf_n)
    assert ne_o, "old: the loss fell in every fit, the claim would not have been made"
    add(sec, "Per model the loss does not fall with alpha in every fit on 2011-2012 (caption cannot say 'every model')",
        "appendix_loss caption", per_fit(pf_o), "", per_fit(pf_n), "HOLDS" if ne_n else "BREAKS",
        f"v2 {rel(OUT / 'fb07/fb07_open_checks.xlsx')} (2_loss_by_alpha)",
        "Not every fit in v2 either, so the caption must stay at the level of six-model means." if ne_n else
        "In v2 the loss falls in every fit, so the caption could now say 'every model'.")


def guardrails_holm():
    sec = "D. Per-model significance (5.1 Holm sentence, Table 1 asterisk)"
    src = f"v2 {rel(OUT / 'fb07/fb07_open_checks.xlsx')} (1_bootstrap_per_model, column sig_holm)"
    bo, bn = fb07(OLD, "1_bootstrap_per_model"), fb07(OUT, "1_bootstrap_per_model")

    def holm(b, spec, window="2011-12"):
        b = b[(b.window == window) & (b.spec == spec)]
        return b.groupby(["comparison", "seed"]).sig_holm.sum().unstack().reindex(columns=SEED_ORDER)
    ho, hn = holm(bo, "base_l1"), holm(bn, "base_l1")
    fmt = lambda h: "; ".join(f"{c}: " + ", ".join(f"{s}:{int(h.loc[c, s])}" for s in SEED_ORDER) for c in h.index)
    add(sec, "Baseline lag 1: after Holm no per-model difference remains significant, in any seed", "5.1",
        fmt(ho), "", fmt(hn), "HOLDS" if int(hn.values.sum()) == 0 else "BREAKS", src,
        "Counts are significant model-year comparisons after Holm per seed.")

    def dt(b):
        b = b[(b.window == "2011-12") & (b.spec == "base_l1") & (b.comparison == "integrated_vs_macro")
              & (b.model == "decision_tree")]
        return b.groupby("seed").sig_pos.sum().reindex(SEED_ORDER).astype(int)
    do, dn = dt(bo), dt(bn)
    check(2, do.loc[42], "DT integrated > macro years seed 42")
    add(sec, "Decision tree: integrated significantly above macro (seed 42: two of two years)", "Table 1 asterisk",
        ", ".join(f"{s}:{do.loc[s]}" for s in SEED_ORDER), f"{dn.loc[42]} years",
        ", ".join(f"{s}:{dn.loc[s]}" for s in SEED_ORDER), "HOLDS" if dn.loc[42] == 2 else "BREAKS",
        src.replace("column sig_holm", "column sig_pos"),
        "Years with a significant bootstrap difference before Holm (sig_pos).")


def guardrails_granularity():
    sec = "E. Granularity: country-year scoring (5.3 / fb15 docstring, supplement supp:bootstrap-cy)"
    src6 = f"v2 {rel(OUT / 'window2011/C_countryyear_per_model_year.csv')}"
    o, n = country_means(OLD, "base_l1"), country_means(OUT, "base_l1")
    check(0.971, o.loc[42, "micro"], "cy micro")
    check(0.772, o.loc[42, "integrated"], "cy integrated")
    check(0.750, o.loc[42, "macro"], "cy macro")
    add(sec, "Baseline lag 1, country-year: micro 0.971 (integrated 0.772, macro 0.750)", "5.3 Granularity, Panel B",
        f"{f3(o.loc[42, 'micro'])} / {f3(o.loc[42, 'integrated'])} / {f3(o.loc[42, 'macro'])}",
        f"{f3(n.loc[42, 'micro'])} / {f3(n.loc[42, 'integrated'])} / {f3(n.loc[42, 'macro'])}",
        " / ".join(rng(n[c]) for c in ("micro", "integrated", "macro")),
        num_verdict([o.loc[42, c] for c in CONFIGS], [n.loc[42, c] for c in CONFIGS]), src6)
    # micro gains, macro and integrated move less, in both directions
    go, gn = [], []
    for spec in ("base_l1", "ext_l1", "base_l2", "ext_l2"):
        go.append(country_means(OLD, spec).loc[42] - bankyear_per_model(OLD, spec).loc[42])
        gn.append(country_means(OUT, spec).loc[42] - bankyear_per_model(OUT, spec).loc[42])
    go, gn = pd.DataFrame(go), pd.DataFrame(gn)
    okg = (gn.micro > gn[["macro", "integrated"]].max(axis=1)).all() and (gn.micro > 0.1).all() \
        and (gn[["macro", "integrated"]] < 0).any().any()
    add(sec, "Micro gains most in every specification (+0.118 to +0.177); macro and integrated move less, both directions",
        "5.3 Granularity", f"micro {go.micro.min():+.3f} to {go.micro.max():+.3f}; others {go[['macro','integrated']].min().min():+.3f} to {go[['macro','integrated']].max().max():+.3f}",
        f"micro {gn.micro.min():+.3f} to {gn.micro.max():+.3f}; others {gn[['macro','integrated']].min().min():+.3f} to {gn[['macro','integrated']].max().max():+.3f}",
        "seed 42 only (as in the paper)",
        ("CHANGES" if okg else "BREAKS"), f"{src6} and A_bankyear_per_model.csv")
    # micro first, with and without LR; full order
    fo, fn, oo, on = [], [], [], []
    okf = True
    for spec in ("base_l1", "ext_l1", "base_l2", "ext_l2"):
        for lr in (True, False):
            a, b = country_means(OLD, spec, lr=lr), country_means(OUT, spec, lr=lr)
            tag = f"{spec}{'' if lr else ' noLR'}"
            fo.append(f"{tag} {first_count(a)}/5")
            fn.append(f"{tag} {first_count(b)}/5")
            okf &= first_count(b) == 5
            oo.append(f"{tag} {count(a, 'mi > in > ma')}/5")
            on.append(f"{tag} {count(b, 'mi > in > ma')}/5")
    add(sec, "Micro first in both sets, at both lags and in every seed, also without LR", "5.3 Granularity",
        ", ".join(fo), "", ", ".join(fn), "HOLDS" if okf else "BREAKS", src6)
    add(sec, "Full order micro > integrated > macro fails only in extended lag 2 (2/5) (docstring, not in the text)",
        "fb15 docstring / 10_*.md", ", ".join(oo), "", ", ".join(on),
        "HOLDS" if oo == on else "CHANGES", src6,
        "Paper text claims only 'micro first'; the full order now also fails in extended lag 1 without LR." if oo != on else "")
    bo_, bn_ = boot(OLD), boot(OUT)
    mi_o = bo_[bo_["diff"].str.startswith("micro")]
    mi_n = bn_[bn_["diff"].str.startswith("micro")]
    add(sec, "Micro's lead over both others excludes zero in every specification and seed (country-cluster bootstrap)",
        "5.3 Granularity, supp:bootstrap-cy", f"{int(mi_o.excludes_zero.sum())}/{len(mi_o)}", "",
        f"{int(mi_n.excludes_zero.sum())}/{len(mi_n)}", "HOLDS" if mi_n.excludes_zero.all() else "BREAKS",
        f"v2 {rel(OUT / 'window2011/fb06_window_2011.xlsx')} (C_bootstrap_2011_12)")

    def b42(b, d):
        r = b[(b.spec == "base_l1") & (b.seed == 42) & (b["diff"] == d)].iloc[0]
        return r.point
    po = [b42(bo_, "micro - integrated"), b42(bo_, "micro - macro")]
    pn = [b42(bn_, "micro - integrated"), b42(bn_, "micro - macro")]
    check(0.198, po[0], "boot mi-in")
    check(0.220, po[1], "boot mi-ma")
    add(sec, "Baseline lag 1, seed 42: gap 0.198 against integrated and 0.220 against macro", "5.3 Granularity",
        f"{f3(po[0])} / {f3(po[1])}", f"{f3(pn[0])} / {f3(pn[1])}", "", num_verdict(po, pn),
        f"v2 {rel(OUT / 'window2011/fb06_window_2011.xlsx')} (C_bootstrap_2011_12)")
    io = bo_[bo_["diff"] == "integrated - macro"]
    in_ = bn_[bn_["diff"] == "integrated - macro"]
    check(5, int(io.excludes_zero.sum()), "int-mac excludes zero")
    add(sec, "Integrated vs macro: interval excludes zero in 5 of 20 seed x specification combinations "
        "('cannot be told apart in most')", "5.3, fb15 docstring", f"{int(io.excludes_zero.sum())}/20", "",
        f"{int(in_.excludes_zero.sum())}/20", "HOLDS" if int(in_.excludes_zero.sum()) == 5 else
        ("CHANGES" if int(in_.excludes_zero.sum()) < 10 else "BREAKS"),
        f"v2 {rel(OUT / 'window2011/fb06_window_2011.xlsx')} (C_bootstrap_2011_12)",
        f"v2: the interval excludes zero in {int(in_.excludes_zero.sum())} of 20, so 'cannot be told apart in most "
        f"seeds and specifications' {'still holds' if int(in_.excludes_zero.sum()) < 10 else 'no longer holds'}"
        + ("." if int(in_.excludes_zero.sum()) == 5 else "; the count changes."))
    # country model, region rule
    co, cn = fb07(OLD, "3_country_model"), fb07(OUT, "3_country_model")
    sel = lambda c, m: c[(c.window == "2011-12") & (c.spec == "base_l1") & (c.models == m)].set_index("seed")
    c6o, c6n = sel(co, "six"), sel(cn, "six")
    check(0.750, c6o.loc[42, "country_model"], "country model")
    dcm = (c6n.country_model - c6o.country_model.reindex(c6n.index)).abs().max()
    add(sec, "Country-level macro model reaches 0.750 (country-year, seed 42)", "5.3 Granularity",
        f3(c6o.loc[42, "country_model"]), f3(c6n.loc[42, "country_model"]), rng(c6n.country_model),
        num_verdict([c6o.loc[42, "country_model"]], [c6n.loc[42, "country_model"]]),
        f"v2 {rel(OUT / 'fb07/fb07_open_checks.xlsx')} (3_country_model)",
        f"Max abs difference old vs v2 over the five seeds: {dcm:.1e}"
        + (" (the country model uses macro data only)." if dcm < 1e-9 else "."))
    lvl_o = f3(c6o.loc[42, "country_model"]) == f3(c6o.loc[42, "bank_macro"])
    lvl_n = f3(c6n.loc[42, "country_model"]) == f3(c6n.loc[42, "bank_macro"])
    go42 = c6o.loc[42, "country_model"] - c6o.loc[42, "bank_macro"]
    gn42 = c6n.loc[42, "country_model"] - c6n.loc[42, "bank_macro"]
    add(sec, "Country model level with the bank-level macro configuration in the reported seed", "5.3 Granularity",
        f"{f3(c6o.loc[42, 'country_model'])} vs {f3(c6o.loc[42, 'bank_macro'])}",
        f"{f3(c6n.loc[42, 'country_model'])} vs {f3(c6n.loc[42, 'bank_macro'])}",
        "below bank-level macro in " + f"{int((c6n.country_model < c6n.bank_macro).sum())}/5",
        "HOLDS" if lvl_n == lvl_o else "BREAKS", f"v2 {rel(OUT / 'fb07/fb07_open_checks.xlsx')} (3_country_model)",
        f"Old: below bank-level macro in {int((c6o.country_model < c6o.bank_macro).sum())}/5 seeds as well, but in "
        f"seed 42 the gap was {go42:+.4f} (level at three decimals). v2 seed 42 gap {gn42:+.3f}, so the two are "
        f"{'still level' if lvl_n else 'no longer level'}.")
    bmi = int(((c6n.country_model < c6n.bank_micro) & (c6n.country_model < c6n.bank_integrated)).sum())
    bmo = int(((c6o.country_model < c6o.bank_micro) & (c6o.country_model < c6o.bank_integrated)).sum())
    add(sec, "Country model below micro and integrated in every seed", "5.3 Granularity", f"{bmo}/5", "", f"{bmi}/5",
        "HOLDS" if bmi == 5 else "BREAKS", f"v2 {rel(OUT / 'fb07/fb07_open_checks.xlsx')} (3_country_model)")
    nlo, nln = sel(co, "noLR"), sel(cn, "noLR")
    so, sn = int((nlo.gap_vs_macro < 0).sum()), int((nln.gap_vs_macro < 0).sum())
    add(sec, "Without LR the country model's gap to bank-level macro changes sign across seeds", "5.3 Granularity",
        f"below macro in {so}/5", f"gap {nln.loc[42, 'gap_vs_macro']:+.3f}", f"below macro in {sn}/5",
        "HOLDS" if 0 < sn < 5 else "BREAKS", f"v2 {rel(OUT / 'fb07/fb07_open_checks.xlsx')} (3_country_model)")
    # region rule and within-region ranking: read the printed lines (not stored in a sheet)
    def txt(base):
        return (base / "window2011" / "fb06_window_2011.txt").read_text(encoding="utf-8")
    rx = re.compile(r"--- window 2011-12 ---.*?region rule \(base panel\) per year \[[^\]]*\], mean ([0-9.]+)", re.S)
    ro, rn = float(rx.search(txt(OLD)).group(1)), float(rx.search(txt(OUT)).group(1))
    check(0.617, ro, "region rule")
    add(sec, "A region-only rule reaches 0.617 in the test years", "5.3 Granularity", f3(ro), f3(rn), "label-only",
        num_verdict([ro], [rn]), f"v2 {rel(OUT / 'window2011/fb06_window_2011.txt')}")
    wx = re.compile(r"--- window 2011-12 ---\s*\nsix  base_l1:.*?\n\s*micro within West ([0-9.]+)-([0-9.]+), within CEE ([0-9.]+)-([0-9.]+)")
    wo, wn = wx.search(txt(OLD)).groups(), wx.search(txt(OUT)).groups()
    okw = min(float(x) for x in wn) >= 0.9
    add(sec, "Micro ranks crisis countries well within Western Europe and within CEE (lag 1)", "5.3 Granularity",
        f"West {wo[0]}-{wo[1]}, CEE {wo[2]}-{wo[3]}", "", f"West {wn[0]}-{wn[1]}, CEE {wn[2]}-{wn[3]}",
        "HOLDS" if okw else "BREAKS", f"v2 {rel(OUT / 'window2011/fb06_window_2011.txt')}")


def guardrails_attribution():
    sec = "F. Attribution (5.3 / indicator appendix), 2011-2012 unless stated"
    src = f"v2 {rel(OUT / 'fb19/fb19_attribution.xlsx')}"
    so, sn = fb19(OLD, "shap_block_shares"), fb19(OUT, "shap_block_shares")
    sel = lambda s, nb, w="2011-12": s[(s.nb == nb) & (s.window == w)].set_index("seed")
    for nb, name, st in (("11a", "baseline", 0.128), ("11b", "extended", 0.086)):
        o, n = sel(so, nb), sel(sn, nb)
        check(st, o.loc[42, "micro_block_mean"], f"share {nb}")
        add(sec, f"SHAP bank-level block share, {name} set", "5.3",
            f"{o.loc[42, 'micro_block_mean']:.1%} ({o.micro_block_mean.min():.1%}-{o.micro_block_mean.max():.1%})",
            f"{n.loc[42, 'micro_block_mean']:.1%}", f"{n.micro_block_mean.min():.1%}-{n.micro_block_mean.max():.1%}",
            num_verdict([o.loc[42, "micro_block_mean"]], [n.loc[42, "micro_block_mean"]], fmt=lambda v: f"{v:.1%}"), src)
    o, n = sel(so, "11a"), sel(sn, "11a")
    lo_, mo_ = o.loc[42, "micro_logistic_regression"], o.loc[42, "micro_mlp"]
    ln_, mn_ = n.loc[42, "micro_logistic_regression"], n.loc[42, "micro_mlp"]
    okq = all(0.22 <= v <= 0.36 for v in (ln_, mn_))
    add(sec, "LR and MLP give the bank-level block about a quarter to a third (baseline, seed 42)", "5.3",
        f"LR {f3(lo_)}, MLP {f3(mo_)}", f"LR {f3(ln_)}, MLP {f3(mn_)}", "", "CHANGES" if okq else "BREAKS", src,
        "" if okq else f"v2 seed 42: LR gives the bank-level block {ln_:.2f} and MLP {mn_:.2f}; the band taken for "
        "'a quarter to a third' is 0.22-0.36.")
    o, n = sel(so, "11b"), sel(sn, "11b")
    nfa_o = int((o.largest_macro_added == "nfa_gdp").sum())
    nfa_n = int((n.largest_macro_added == "nfa_gdp").sum())
    check(0.378, o.loc[42, "macro_added_share"], "macro additions")
    add(sec, "The four macro additions take 38% (NFA change largest in every seed)", "5.3",
        f"{o.loc[42, 'macro_added_share']:.1%} ({o.macro_added_share.min():.1%}-{o.macro_added_share.max():.1%}); NFA largest {nfa_o}/5",
        f"{n.loc[42, 'macro_added_share']:.1%}", f"{n.macro_added_share.min():.1%}-{n.macro_added_share.max():.1%}; NFA largest {nfa_n}/5",
        ("HOLDS" if f"{o.loc[42, 'macro_added_share']:.0%}" == f"{n.loc[42, 'macro_added_share']:.0%}" else "CHANGES")
        if nfa_n == 5 else "BREAKS", src, "Paper precision: whole percent.")
    add(sec, "The three bank-level additions take about 2%", "5.3",
        f"{o.micro_added_share.min():.1%}-{o.micro_added_share.max():.1%}", f"{n.loc[42, 'micro_added_share']:.1%}",
        f"{n.micro_added_share.min():.1%}-{n.micro_added_share.max():.1%}",
        "HOLDS" if n.micro_added_share.min() >= 0.015 and n.micro_added_share.max() < 0.025 else "CHANGES", src,
        "Lowest seed rounds to 1%." if n.micro_added_share.min() < 0.015 else "")
    to, tn = top3(OLD), top3(OUT)
    want = {"l_assets", "p_roa", "p_nim"}
    ko = sum(set(v) == want for v in to.values())
    kn = sum(set(v) == want for v in tn.values())
    check(5, ko, "top3 every seed")
    add(sec, "Lag 1 micro configuration: log total assets, ROA and NIM are the top three in every seed", "5.3, appendix_indicators",
        f"{ko}/5 seeds", ", ".join(tn[42]), f"{kn}/5 seeds; " + "; ".join(f"{s}: {', '.join(tn[s])}" for s in SEED_ORDER if s != 42),
        "HOLDS" if kn == 5 else "BREAKS", src + " (micro_config_ranks)",
        (f"Log total assets in the top three in {sum('l_assets' in v for v in tn.values())}/5 v2 seeds; features "
         f"entering the v2 top three: {', '.join(sorted(set(f for v in tn.values() for f in v) - want))}. "
         "The printed appendix uses 2010-2012 for lag 1; see section N.") if kn < 5 else "")
    do, dn = fb21(OLD), fb21(OUT)
    dsrc = f"v2 {rel(OUT / 'fb21_direction_2011-12.csv')}"

    def d(df, spec, feat):
        r = df[(df.spec == spec) & (df.feature == feat)].iloc[0]
        return r

    def dtxt(r):
        return f"up {r.seeds_up}/5, down {r.seeds_down}/5 ({r.direction_all_seeds}), rank {r.rank_min}-{r.rank_max}"
    for feat, name, want_up in (("l_assets", "Larger banks higher risk (log total assets)", True),
                                ("p_roa", "Higher ROA lower risk", False)):
        ro, rn = d(do, "11a", feat), d(dn, "11a", feat)
        ok = (rn.seeds_up if want_up else rn.seeds_down) == 5
        add(sec, f"Lag 1 direction: {name}, every seed", "5.3, appendix_indicators", dtxt(ro), "", dtxt(rn),
            "HOLDS" if ok else "BREAKS", dsrc)
    for feat, name in (("p_roe", "ROE"), ("p_nim", "NIM")):
        ro, rn = d(do, "11a", feat), d(dn, "11a", feat)
        add(sec, f"Lag 1 direction: {name} has no stable direction", "5.3, appendix_indicators", dtxt(ro), "", dtxt(rn),
            "HOLDS" if rn.direction_all_seeds == "not stable" else "BREAKS", dsrc)
    ok_eq = all(d(dn, s, "c_eqratio").direction_all_seeds == "not stable" for s in ("11a", "11c")) and \
        d(dn, "11a", "c_leverage").direction_all_seeds == "not stable"
    add(sec, "Equity ratio no direction at either horizon; leverage none at lag 1", "5.3, appendix_indicators",
        f"eqratio 11a {dtxt(d(do, '11a', 'c_eqratio'))}; leverage 11a {dtxt(d(do, '11a', 'c_leverage'))}", "",
        f"eqratio 11a {dtxt(d(dn, '11a', 'c_eqratio'))}; 11c {dtxt(d(dn, '11c', 'c_eqratio'))}; leverage 11a {dtxt(d(dn, '11a', 'c_leverage'))}",
        "HOLDS" if ok_eq else "BREAKS", dsrc)
    a2o, a2n = do[do.spec == "11c"].sort_values("rank_min"), dn[dn.spec == "11c"].sort_values("rank_min")
    lev = d(dn, "11c", "c_leverage")
    ok2 = list(a2n.feature[:2]) == ["l_assets", "c_leverage"] and lev.seeds_up >= 4
    add(sec, "Lag 2: log total assets first, leverage second, higher leverage higher risk (4/5)", "5.3, appendix_indicators",
        f"top two {', '.join(a2o.feature[:2])}; leverage {dtxt(d(do, '11c', 'c_leverage'))}", "",
        f"top two {', '.join(a2n.feature[:2])}; leverage {dtxt(lev)}", "HOLDS" if ok2 else "BREAKS", dsrc)
    ho, hn = fb19(OLD, "h_statistic"), fb19(OUT, "h_statistic")
    hw = lambda h, nbs: h[(h.window == "2011-12") & h.nb.isin(nbs)]
    add(sec, "Friedman's H^2: median 0.000 in each specification", "5.3",
        f"max median {hw(ho, ['11a', '11b', '11c', '11d'])['median'].max():.4f}", "",
        f"max median {hw(hn, ['11a', '11b', '11c', '11d'])['median'].max():.4f}",
        "HOLDS" if f3(hw(hn, ['11a', '11b', '11c', '11d'])['median'].max()) == "0.000" else "BREAKS",
        src + " (h_statistic)")

    def hshare(h, nbs):
        x = hw(h, nbs)
        mods = sorted(set(m for v in x.models_ge_010.dropna() for m in re.findall(r"[a-z_]+", str(v)) if m not in ("nan",)))
        return x.share_ge_010.max(), mods
    for nbs, lag in ((["11a", "11b"], 1), (["11c", "11d"], 2)):
        (vo, mo2), (vn, mn2) = hshare(ho, nbs), hshare(hn, nbs)
        check({1: 0.024, 2: 0.015}[lag], vo, f"H2 share lag {lag}")
        same = f"{vo:.1%}" == f"{vn:.1%}"
        within = float(f"{vn:.3f}") <= float(f"{vo:.3f}")
        models_ok = mo2 == mn2 if lag == 1 else True          # the paper names the model (MLP) only at lag 1
        v = "HOLDS" if same and mo2 == mn2 else ("CHANGES" if within and models_ok else "BREAKS")
        if v == "HOLDS":
            note = ""
        elif not within:
            note = (f"The paper's bound 'at most {vo:.1%}' is exceeded: v2 reaches {vn:.1%}"
                    + (f", and the models are {', '.join(mn2)} instead of {', '.join(mo2)}" if mn2 != mo2 else "")
                    + ". The paper sentence is false as written.")
        elif not models_ok:
            note = (f"The share stays within the bound, but the pairs come from {', '.join(mn2)} instead of "
                    f"{', '.join(mo2)} only, so 'all of them come from the MLP' is false as written.")
        else:
            note = (f"Still within the bound (v2 {vn:.1%})" + (f"; models now {', '.join(mn2)}" if mn2 != mo2 else "") + ".")
        add(sec, f"Lag {lag}: at most {vo:.1%} of feature pairs have H^2 >= 0.10 ({', '.join(mo2)})", "5.3",
            f"{vo:.1%} ({', '.join(mo2)})", "", f"{vn:.1%} ({', '.join(mn2)})", v, src + " (h_statistic)", note)
    po, pn = fb19(OLD, "product_terms"), fb19(OUT, "product_terms")
    for nb, st in (("11a", (0.896, 0.884)), ("11b", (0.932, 0.923))):
        a, b = sel(po, nb), sel(pn, nb)
        check(st[0], a.loc[42, "lr_integrated"], "pt")
        check(st[1], a.loc[42, "lr_with_products"], "pt")
        fo = int((a.lr_with_products < a.lr_integrated).sum())
        fn = int((b.lr_with_products < b.lr_integrated).sum())
        add(sec, f"LR product terms lower the integrated LR AUROC ({'baseline' if nb == '11a' else 'extended'}, lag 1), every seed",
            "5.3", f"{f3(a.loc[42, 'lr_integrated'])} -> {f3(a.loc[42, 'lr_with_products'])}, falls {fo}/5",
            f"{f3(b.loc[42, 'lr_integrated'])} -> {f3(b.loc[42, 'lr_with_products'])}", f"falls {fn}/5",
            ("HOLDS" if num_verdict(a.loc[42, ["lr_integrated", "lr_with_products"]], b.loc[42, ["lr_integrated", "lr_with_products"]]) == "HOLDS" else "CHANGES")
            if fn == 5 else "BREAKS", src + " (product_terms)")
    ro, rn = fb19(OLD, "regime_split"), fb19(OUT, "regime_split")

    def pooled(r):
        s = r[((r.nb.isin(["11a", "11b"])) & (r.window == "2010-12")) | r.nb.isin(["11c", "11d"])]
        return s.groupby("seed").apply(lambda g: (int((g.p < 0.05).sum()), len(g)), include_groups=False)
    qo, qn = pooled(ro), pooled(rn)
    mx_o, mx_n = max(v[0] for v in qo), max(v[0] for v in qn)
    check(4, mx_o, "regime 4/48")
    add(sec, "Regime split (2010-2012): at most 8% significant = 4 of the 48 comparisons per seed", "5.3",
        f"max {mx_o}/48 = {mx_o / 48:.1%} (" + ", ".join(f"{s}:{qo[s][0]}" for s in SEED_ORDER) + ")",
        f"{qn[42][0]}/48", f"max {mx_n}/48 = {mx_n / 48:.1%} (" + ", ".join(f"{s}:{qn[s][0]}" for s in SEED_ORDER) + ")",
        "HOLDS" if mx_n == mx_o else ("CHANGES" if mx_n < mx_o else "BREAKS"), src + " (regime_split, p < 0.05; 11a/11b on 2010-12, 11c/11d on 2011-12)",
        (f"'At most {mx_o / 48:.0%}' is still an upper bound but no longer the maximum; the v2 maximum is {mx_n} of 48 "
         f"({mx_n / 48:.0%})." if mx_n < mx_o else
         (f"The v2 maximum {mx_n} of 48 ({mx_n / 48:.0%}) exceeds 'at most {mx_o / 48:.0%}'." if mx_n > mx_o else "")))

    def recession(r):
        s = r[(r.nb == "11a") & (r.window == "2010-12")]
        m = s.groupby(["seed", "regime"]).gain.mean().unstack()
        return int((m["recession"] > m["expansion"]).sum())
    rco, rcn = recession(ro), recession(rn)
    add(sec, "Regime split (2010-2012), baseline lag 1: the integration gain is never larger in recession", "5.3",
        f"larger in recession in {rco}/5 seeds", "", f"larger in recession in {rcn}/5 seeds",
        "HOLDS" if rcn == 0 else "BREAKS", src + " (regime_split)")


def guardrails_eqw():
    sec = "G. Equal country-year weights (19_*.md, moved to 2011-2012 by fb12)"
    so = f"old {rel(OLD_EQW)} (sheet per_year, run eqw1, 11a, filtered to 2011-2012 as in scripts/fb12_eqw_2011.py)"
    src = f"v2 {rel(MAIN / 'outputs/eqweight/eqw_scores.xlsx')} (same filter)"
    o, n = eqw_2011(OLD_EQW), eqw_2011(MAIN / "outputs/eqweight/eqw_scores.xlsx")
    eo, en = o.loc[("11a", 42, "eqw1")], n.loc[("11a", 42, "eqw1")]
    for c, v in (("micro", 0.946), ("macro", 0.790), ("integrated", 0.818)):
        check(v, eo[c], f"eqw {c}")
    # the v2 'published' run must equal the v2 country-year scoring of fb06 (seed 42, baseline lag 1)
    pub = n.loc[("11a", 42, "published")]
    cy = country_means(OUT, "base_l1").loc[42]
    assert all(abs(pub[c] - cy[c]) < 1e-9 for c in CONFIGS), (pub, cy)
    x = n.xs(("11a", "eqw1"), level=["nb", "run"])
    xo = o.xs(("11a", "eqw1"), level=["nb", "run"])
    add(sec, "Baseline lag 1, country-year, equal weights (seed 42): micro / macro / integrated 0.946 / 0.790 / 0.818",
        "5.3 robustness (eqw)", " / ".join(f3(eo[c]) for c in CONFIGS), " / ".join(f3(en[c]) for c in CONFIGS),
        " / ".join(rng(x[c]) for c in CONFIGS), num_verdict(eo.values, en.values), f"{so}; {src}")
    add(sec, "Under equal weights the ordering micro > integrated > macro holds in every seed (baseline lag 1)",
        "5.3 robustness (eqw)", f"{count(xo, 'mi > in > ma')}/5", orders(x).loc[42],
        f"{count(x, 'mi > in > ma')}/5", "HOLDS" if count(x, "mi > in > ma") == 5 else "BREAKS", src)
    x11b, xo11b = n.xs(("11b", "eqw1"), level=["nb", "run"]), o.xs(("11b", "eqw1"), level=["nb", "run"])
    add(sec, "Equal weights, extended set: ordering micro > integrated > macro in every seed", "5.3 robustness (eqw)",
        f"{count(xo11b, 'mi > in > ma')}/5", orders(x11b).loc[42], f"{count(x11b, 'mi > in > ma')}/5",
        "HOLDS" if count(x11b, "mi > in > ma") == 5 else "BREAKS", src)
    # 2010-2012 five-seed means of 19_*.md (country-years), for reference
    a, b = eqw_2010(OLD_EQW), eqw_2010(MAIN / "outputs/eqweight/eqw_scores.xlsx")
    check(0.883, a.loc[("11a", "eqw1"), "micro"], "19 md eqw micro")
    add(sec, "19_*.md (2010-2012), five-seed mean country-year AUROC under equal weights, baseline: 0.883 / 0.718 / 0.734",
        "superseded window (reference only)", " / ".join(f3(a.loc[("11a", "eqw1"), c]) for c in CONFIGS), "",
        " / ".join(f3(b.loc[("11a", "eqw1"), c]) for c in CONFIGS),
        num_verdict(a.loc[("11a", "eqw1")].values, b.loc[("11a", "eqw1")].values),
        f"old {rel(OLD_EQW)}; v2 {rel(MAIN / 'outputs/eqweight/eqw_scores.xlsx')} (sheet all_six, run eqw1, 11a, mean over seeds)")


def guardrails_precrisis():
    sec = "H. Pre-crisis leave-one-country-out (PRECRISIS.md rules, lag 1)"
    po_path = MAIN / "outputs/precrisis_pre_v2/evaluation_lag1.xlsx"
    pn_path = MAIN / "outputs/precrisis/evaluation_lag1.xlsx"
    (ro, so), (rn, sn) = precrisis(po_path), precrisis(pn_path)
    assert sorted(sn.seed.unique()) == sorted(SEEDS), "v2 evaluation must cover all five seeds"
    r7o, r7n = ro[ro.year == 2007].set_index("dataset"), rn[rn.year == 2007].set_index("dataset")
    nul_o, nul_n = (~r7o.above_region_all_seeds).all(), (~r7n.above_region_all_seeds).all()
    src = f"old {rel(po_path)}; v2 {rel(pn_path)} (sheet rules, year 2007)"
    rx = lambda r: ", ".join(f"{AB[c]} {r.loc[c, 'auroc_min']:.3f}-{r.loc[c, 'auroc_max']:.3f}" for c in CONFIGS)
    check(0.766, r7o.loc["micro", "auroc_min"], "precrisis micro min")
    check(0.807, r7o.loc["micro", "auroc_max"], "precrisis micro max")
    add(sec, "Rule 1: no configuration's 2007 country-level AUROC is above the region rule (0.851) in all seeds: null",
        "5.3 / supplement (pre-crisis)", rx(r7o),
        ", ".join(f"{AB[c]} {r7n.loc[c, 'auroc_seed42']:.3f}" for c in CONFIGS), rx(r7n),
        "HOLDS" if nul_o and nul_n else "BREAKS", src,
        f"Micro's 2007 AUROC moves from {r7o.loc['micro', 'auroc_min']:.3f}-{r7o.loc['micro', 'auroc_max']:.3f} to "
        f"{r7n.loc['micro', 'auroc_min']:.3f}-{r7n.loc['micro', 'auroc_max']:.3f} over the five seeds; the highest 2007 "
        f"AUROC of any configuration and seed is {r7n.auroc_max.max():.3f}, against the 0.851 hurdle.")
    c7o, c7n = so[so.year == 2007], sn[sn.year == 2007]
    cee = lambda c: c.pivot(index="seed", columns="dataset", values="auroc_cee")[CONFIGS]
    ao, an = cee(c7o), cee(c7n)
    only_o = bool((ao.micro > 0.5).all() and not (ao.macro > 0.5).all() and not (ao.integrated > 0.5).all())
    only_n = bool((an.micro > 0.5).all() and not (an.macro > 0.5).all() and not (an.integrated > 0.5).all())
    add(sec, "Rule 2: micro is the only configuration above chance (0.5) within CEE in 2007, in every seed",
        "5.3 / supplement (pre-crisis)",
        "seeds above 0.5: " + ", ".join(f"{AB[c]} {int((ao[c] > 0.5).sum())}/5 ({rng(ao[c])})" for c in CONFIGS),
        ", ".join(f"{AB[c]} {an.loc[42, c]:.3f}" for c in CONFIGS),
        "seeds above 0.5: " + ", ".join(f"{AB[c]} {int((an[c] > 0.5).sum())}/5 ({rng(an[c])})" for c in CONFIGS),
        "HOLDS" if only_o == only_n else "BREAKS", src.replace("rules", "per_seed_year"),
        (f"v2 seed 42: micro {an.loc[42, 'micro']:.3f}, macro {an.loc[42, 'macro']:.3f}, integrated "
         f"{an.loc[42, 'integrated']:.3f} within CEE"
         + (" (micro the only one above 0.5"
            + (f", which is new in v2: old seed 42 had macro {ao.loc[42, 'macro']:.3f} and micro {ao.loc[42, 'micro']:.3f})"
               if ao.loc[42].idxmax() != "micro" else ")")
            if (an.loc[42] > 0.5).sum() == 1 and an.loc[42, "micro"] > 0.5 else "")
         + f". Across seeds micro is at or below 0.5 in {int((an.micro <= 0.5).sum())} of 5.") if not only_n else "")


def guardrails_coverage():
    sec = "I. ORBIS coverage (3.1, supp:coverage), balance-sheet years 2009-2011, lag-1 sample"
    so, mo, co, no = coverage(OLD)
    sn, mn, cn, nn = coverage(OUT)
    csv = pd.read_csv(OLD / "fb08/supp_coverage_table_data.csv").dropna(subset=["cov"]).set_index("country_iso")
    assert np.allclose(csv["cov"].reindex(so.index), so), "coverage method does not reproduce supp_coverage_table_data.csv"
    src = f"old {rel(OLD / 'fb08/fb08_orbis_coverage.xlsx')}; v2 {rel(OUT / 'fb08/fb08_orbis_coverage.xlsx')} (lag1_coverage_long)"
    add(sec, "Median country coverage 57% of consolidated banking assets", "3.1",
        f"{mo:.1%}", f"{mn:.1%}", "data step (no seed)", num_verdict([mo], [mn], fmt=lambda v: f"{v:.0%}"), src,
        "Mean of coverage_all over 2009-2011 per country, median over the 24 countries with ECB data (HR has none).")
    add(sec, "Crisis vs non-crisis countries: median coverage 0.58 vs 0.52", "3.1, supp:coverage",
        f"{co:.2f} vs {no:.2f}", f"{cn:.2f} vs {nn:.2f}", "data step (no seed)",
        num_verdict([co, no], [cn, nn], fmt=lambda v: f"{v:.2f}"), src)
    big = (sn - so).abs().sort_values(ascending=False)
    big = big[big > 0.005]
    add(sec, "Per-country coverage table (supp:coverage)", "supplement", "", "", "",
        "HOLDS" if big.empty else "CHANGES", src,
        "Countries whose 2009-2011 coverage moves by more than 0.005: " +
        (", ".join(f"{k} {so[k]:.3f} -> {sn[k]:.3f}" for k in big.index) if not big.empty else "none"))


def loss_2010_12():
    sec = "J. 09_loss_rule_claim_check.md (2010-2012, baseline lag 1; superseded window, for reference)"
    src = f"v2 {rel(OUT / 'window2011/fb06_window_2011.xlsx')} (B_threshold_means, window 2010-12)"
    bo, bn = thresholds(OLD, "base_l1", window="2010-12"), thresholds(OUT, "base_l1", window="2010-12")
    lo, ln = tval(bo, "L", 42), tval(bn, "L", 42)
    for c, v in (("micro", 0.172), ("integrated", 0.261), ("macro", 0.266)):
        check(v, lo[c], f"09 L {c}")
    add(sec, "Loss rule L0.8 micro / macro / integrated; micro lowest in every seed", "old 5.1 (2010-2012)",
        " / ".join(f3(lo[c]) for c in CONFIGS) + f"; micro lowest {lowest(bo, 'L').get('micro', 0)}/5",
        " / ".join(f3(ln[c]) for c in CONFIGS), f"micro lowest {lowest(bn, 'L').get('micro', 0)}/5",
        ("CHANGES" if num_verdict(lo.values, ln.values) == "CHANGES" else "HOLDS")
        if lowest(bn, "L").get("micro", 0) == 5 else "BREAKS", src)
    fo, fn = lowest(bo, "far"), lowest(bn, "far")
    add(sec, "Macro has the lowest false alarm rate in every seed", "old 5.1 (2010-2012)", str(fo),
        tval(bn, "far", 42).idxmin(), str(fn), "HOLDS" if fn.get("macro", 0) == 5 else "BREAKS", src)
    mo_, mn_ = tval(bo, "mr", 42), tval(bn, "mr", 42)
    check(0.025, mo_["micro"], "09 MR micro")
    add(sec, "Micro has the lowest miss rate (0.025), every seed", "old 5.1 (2010-2012)",
        f"{f3(mo_['micro'])}; {lowest(bo, 'mr')}", f3(mn_["micro"]), str(lowest(bn, "mr")),
        ("CHANGES" if f3(mo_["micro"]) != f3(mn_["micro"]) else "HOLDS") if lowest(bn, "mr").get("micro", 0) == 5 else "BREAKS", src)
    to, tn = tval(bo, "thr", 42), tval(bn, "thr", 42)
    co = int(tval(bo, "thr").apply(lambda r: r.micro > r.macro > r.integrated, axis=1).sum())
    cn = int(tval(bn, "thr").apply(lambda r: r.micro > r.macro > r.integrated, axis=1).sum())
    add(sec, "Cut-offs 0.19 / 0.11 / 0.08 (micro / macro / integrated), order micro > macro > integrated in every seed",
        "old 5.1 (2010-2012)", " / ".join(f"{to[c]:.2f}" for c in CONFIGS) + f"; order {co}/5",
        " / ".join(f"{tn[c]:.2f}" for c in CONFIGS), f"order {cn}/5", "CHANGES" if cn == 5 else "BREAKS", src)
    uo, un = tval(bo, "useful").gt(0).sum(), tval(bn, "useful").gt(0).sum()
    add(sec, "At alpha 0.8 micro beats always alarming in every seed; integrated and macro never do", "old 5.1 (2010-2012)",
        ", ".join(f"{AB[c]} {uo[c]}/5" for c in CONFIGS), "", ", ".join(f"{AB[c]} {un[c]}/5" for c in CONFIGS),
        "HOLDS" if (un["micro"], un["macro"], un["integrated"]) == (5, 0, 0) else "BREAKS", src)


# ---------------------------------------------------------------------------------------------- printed numbers (final review)
# Every number below is transcribed from the paper (05_results.tex, supplement.tex, appendix_loss.tex,
# appendix_indicators.tex) and asserted against the old outputs with check(); the v2 value comes from the v2 outputs.
MS = {"LR": "logistic_regression", "DT": "decision_tree", "RF": "random_forest", "XGB": "xgboost", "LGBM": "lightgbm",
      "MLP": "mlp"}
T1 = {  # Table 1: micro AUROC, AUPRC, macro AUROC, AUPRC, integrated AUROC, AUPRC (seed 42, 2011-2012)
    "base_l1": {"LR": (0.976, 0.945, 0.891, 0.861, 0.896, 0.858), "DT": (0.721, 0.483, 0.398, 0.255, 0.733, 0.488),
                "RF": (0.895, 0.792, 0.812, 0.757, 0.835, 0.774), "XGB": (0.859, 0.696, 0.679, 0.665, 0.781, 0.672),
                "LGBM": (0.881, 0.759, 0.814, 0.752, 0.760, 0.642), "MLP": (0.785, 0.589, 0.804, 0.776, 0.693, 0.581)},
    "base_l2": {"LR": (0.953, 0.873, 0.878, 0.799, 0.884, 0.787), "DT": (0.574, 0.341, 0.529, 0.278, 0.557, 0.317),
                "RF": (0.787, 0.589, 0.855, 0.743, 0.869, 0.797), "XGB": (0.728, 0.501, 0.566, 0.504, 0.613, 0.400),
                "LGBM": (0.724, 0.497, 0.501, 0.383, 0.660, 0.496), "MLP": (0.715, 0.502, 0.649, 0.504, 0.549, 0.401)}}
SUPP_2010 = {"LR": (0.864, 0.755, 0.739, 0.688, 0.739, 0.679), "DT": (0.652, 0.412, 0.520, 0.354, 0.664, 0.417),
             "RF": (0.767, 0.611, 0.641, 0.577, 0.645, 0.577), "XGB": (0.749, 0.551, 0.641, 0.539, 0.713, 0.540),
             "LGBM": (0.757, 0.592, 0.697, 0.611, 0.680, 0.529), "MLP": (0.701, 0.498, 0.613, 0.581, 0.542, 0.444),
             "Mean": (0.748, 0.570, 0.642, 0.558, 0.664, 0.531)}
SUPP_2010_LRND = (0.612, 0.412, 0.490)
PERS_YEAR = {(1, 2010): (0.540, 0.460, 0.425, 0.618), (1, 2011): (0.840, 0.688, 0.674, 1.000),
             (1, 2012): (0.866, 0.777, 0.892, 1.000), (2, 2011): (0.682, 0.702, 0.713, 0.616),
             (2, 2012): (0.812, 0.624, 0.665, 1.000)}
SUPP_T2 = {  # MR, FAR, L0.8 for micro, macro, integrated (seed 42, 2011-2012)
    "base_l1": {"LR": (0.000, 0.434, 0.087, 0.000, 0.843, 0.169, 0.000, 0.843, 0.169),
                "DT": (0.011, 0.931, 0.195, 0.000, 1.000, 0.200, 0.000, 1.000, 0.200),
                "RF": (0.024, 0.696, 0.158, 0.322, 0.517, 0.361, 0.322, 0.585, 0.375),
                "XGB": (0.046, 0.660, 0.169, 0.368, 0.482, 0.391, 0.395, 0.478, 0.411),
                "LGBM": (0.018, 0.729, 0.160, 0.362, 0.260, 0.342, 0.388, 0.265, 0.364),
                "MLP": (0.040, 0.684, 0.169, 0.091, 0.651, 0.203, 0.108, 0.635, 0.213)},
    "base_l2": {"LR": (0.041, 0.379, 0.108, 0.000, 0.898, 0.180, 0.000, 0.898, 0.180),
                "DT": (0.000, 1.000, 0.200, 0.000, 1.000, 0.200, 0.000, 1.000, 0.200),
                "RF": (0.109, 0.512, 0.190, 0.075, 0.662, 0.192, 0.000, 0.660, 0.132),
                "XGB": (0.034, 0.874, 0.202, 0.000, 0.905, 0.181, 0.000, 0.832, 0.166),
                "LGBM": (0.062, 0.817, 0.213, 0.288, 0.606, 0.351, 0.021, 0.846, 0.186),
                "MLP": (0.048, 0.896, 0.218, 0.404, 0.550, 0.433, 0.411, 0.525, 0.434)}}
APP_LOSS = {  # L0.7, L0.8, L0.9 for micro, macro, integrated (baseline lag 1, seed 42, 2011-2012)
    "LR": (0.130, 0.087, 0.043, 0.244, 0.169, 0.084, 0.253, 0.169, 0.084),
    "DT": (0.285, 0.195, 0.103, 0.442, 0.200, 0.100, 0.300, 0.200, 0.100),
    "RF": (0.171, 0.158, 0.091, 0.378, 0.361, 0.343, 0.401, 0.375, 0.349),
    "XGB": (0.230, 0.169, 0.081, 0.402, 0.391, 0.380, 0.420, 0.411, 0.403),
    "LGBM": (0.228, 0.160, 0.090, 0.319, 0.342, 0.352, 0.351, 0.364, 0.376),
    "MLP": (0.226, 0.169, 0.104, 0.259, 0.203, 0.123, 0.266, 0.213, 0.161),
    "Mean": (0.212, 0.156, 0.085, 0.341, 0.278, 0.230, 0.332, 0.289, 0.245)}
PANEL_A = {  # spec: full model, (minus bank-level block: seed 42, min, max), (minus macro block: seed 42, min, max)
    "base_l1": (0.783, (-0.050, -0.055, -0.020), (0.070, 0.034, 0.073)),
    "base_l2": (0.689, (-0.026, -0.053, -0.026), (0.058, 0.011, 0.060)),
    "ext_l1": (0.866, (-0.009, -0.022, 0.001), (-0.055, -0.066, -0.029)),
    "ext_l2": (0.755, (0.007, -0.042, 0.032), (-0.017, -0.041, -0.011))}
ONSET = {"base_l1": (0.865, 0.883, 0.884), "base_l2": (0.844, 0.855, 0.870), "ext_l1": (0.885, 0.875, 0.899),
         "ext_l2": (0.844, 0.857, 0.876)}  # micro, macro, integrated (Panel B / supp:robust-all)
MAIN_REF = {"ext_l1": (0.811, 0.857, 0.866), "ext_l2": (0.738, 0.762, 0.755)}
CY = {"base_l2": (0.906, 0.741, 0.783), "ext_l1": (0.945, 0.825, 0.862), "ext_l2": (0.915, 0.795, 0.793)}
BOOT_CY = {  # (point, lo, hi, seeds excluding zero) for mi-in, mi-ma, in-ma (supp:bootstrap-cy)
    "base_l1": ((0.198, 0.122, 0.273, 5), (0.220, 0.156, 0.286, 5), (0.022, -0.024, 0.066, 2)),
    "ext_l1": ((0.083, 0.019, 0.154, 5), (0.120, 0.053, 0.193, 5), (0.036, 0.003, 0.079, 2)),
    "base_l2": ((0.123, 0.040, 0.207, 5), (0.164, 0.080, 0.251, 5), (0.041, 0.006, 0.078, 1)),
    "ext_l2": ((0.122, 0.049, 0.203, 5), (0.120, 0.047, 0.206, 5), (-0.002, -0.031, 0.026, 0))}
COV_BANKS = {"AT": (3, 0.33), "BE": (10, 0.98), "BG": (5, 0.40), "HR": (6, None), "CZ": (7, 0.71), "DK": (16, 0.90),
             "EE": (3, 0.76), "FI": (7, 0.44), "FR": (88, 1.50), "DE": (14, 0.59), "GR": (6, 0.52), "HU": (8, 0.75),
             "IE": (7, 0.52), "IT": (30, 0.90), "LV": (6, 0.57), "LT": (3, 0.39), "LU": (4, 0.10), "NL": (15, 0.65),
             "PL": (13, 0.56), "PT": (9, 0.57), "RO": (5, 0.48), "SK": (6, 0.77), "SI": (4, 0.53), "ES": (23, 0.71),
             "SE": (7, 0.49)}
APP_IND = {  # feature: (lag-1 rank, share range, direction), (lag-2 rank, share range, direction); appendix_indicators
    "l_assets": (("1-3", "12.4-12.8", "+"), ("1", "12.8-13.4", "+")),
    "p_roe": (("1-3", "11.5-12.8", "-"), ("3", "8.9-9.3", "none")),
    "p_roa": (("2-3", "11.5-12.6", "-"), ("8-11", "5.0-5.8", "none")),
    "p_nim": (("4", "9.7-11.0", "- (3/5)"), ("4-5", "8.0-8.5", "none")),
    "r_dep_liab": (("5", "7.0-8.3", "none"), ("10-11", "4.7-5.0", "none")),
    "c_leverage": (("6-7", "5.9-6.8", "none"), ("2", "10.1-10.5", "+ (4/5)")),
    "inc_nii": (("6-8", "5.5-6.2", "none"), ("14-15", "3.2-3.7", "none")),
    "l_loans": (("7-8", "5.3-5.9", "none"), ("4-5", "7.8-8.2", "none")),
    "c_eqratio": (("9", "4.5-5.2", "none"), ("6", "7.0-7.6", "none")),
    "x_dep": (("10-11", "3.7-4.6", "none"), ("8-9", "5.5-6.1", "-")),
    "x_loans_gross": (("10-12", "3.7-4.2", "none"), ("12-15", "3.6-4.5", "none")),
    "r_loans_assets": (("11-13", "3.7-4.1", "none"), ("7", "6.3-6.9", "none")),
    "inc_op": (("11-14", "3.4-4.1", "none"), ("9-11", "4.9-5.3", "+ (3/5)")),
    "x_ib_liab": (("13-14", "3.5-3.9", "none"), ("13-14", "4.1-4.4", "none")),
    "r_cti": (("15", "3.0-3.5", "none"), ("12-13", "4.4-4.6", "none"))}
LOCO_BANKYEARS = {}


def cells(vals, fmt=f3):
    return " ".join(fmt(v) for v in vals)


def grid_row(sec, claim, where, paper, old, new, src, new5="", note="", fmt=f3):
    """paper / old / new: equal-length tuples of cells. Old must equal the paper's printed value; verdict on new."""
    for i, (pv, ov) in enumerate(zip(paper, old)):
        check(pv, ov, f"{claim} cell {i}")
    changed = [i for i, (ov, nv) in enumerate(zip(old, new)) if fmt(ov) != fmt(nv)]
    if changed:
        note = (f"{len(changed)} of {len(old)} cells differ at the printed precision; max abs difference "
                f"{max(abs(old[i] - new[i]) for i in changed):.3f}." + (f" {note}" if note else ""))
    add(sec, claim, where, cells(old, fmt), cells(new, fmt), new5, "HOLDS" if not changed else "CHANGES", src, note)


def count_verdict(old_count, new_count):
    """Seed-count claims: same count HOLDS; a 5/5 claim that is no longer 5/5 BREAKS; otherwise CHANGES."""
    if new_count == old_count:
        return "HOLDS"
    return "BREAKS" if old_count == 5 else "CHANGES"


def per_model_bankyear(base, spec, window="2011-12", seed=42):
    a = pd.read_csv(base / "window2011" / "A_bankyear_per_model.csv")
    return a[(a.window == window) & (a.spec == spec) & (a.variant == "baseline_t1") & (a.seed == seed)]


def t1_cells(a, model):
    x = a[a.model == model].set_index("config")
    return tuple(float(x.loc[c, m]) for c in CONFIGS for m in ("auroc", "auprc"))


def table1_and_text():
    sec = "K. Table 1, supplement main tables and the 5.1 text (final review additions)"
    srcA = f"v2 {rel(OUT / 'window2011/A_bankyear_per_model.csv')} (seed 42, baseline_t1)"
    for spec, lag in (("base_l1", 1), ("base_l2", 2)):
        ao, an = per_model_bankyear(OLD, spec), per_model_bankyear(OUT, spec)
        for name, m in MS.items():
            grid_row(sec, f"Table 1 lag {lag}, {name}: AUROC AUPRC for micro, macro, integrated", "Table 1",
                     T1[spec][name], t1_cells(ao, m), t1_cells(an, m), srcA,
                     note="LR includes the country dummies." if name == "LR" else "")
    # AUPRC text: micro highest mean in seed 42 at both lags, another configuration ahead in two of five seeds
    old_t, new_t, ok42 = [], [], True
    for spec, lag in (("base_l1", 1), ("base_l2", 2)):
        o, n = bank_means(OLD, spec, metric="auprc"), bank_means(OUT, spec, metric="auprc")
        old_t.append(f"lag {lag}: seed 42 first {o.loc[42].idxmax()}, micro first {first_count(o)}/5")
        new_t.append(f"lag {lag}: seed 42 first {n.loc[42].idxmax()}, micro first {first_count(n)}/5")
        ok42 &= n.loc[42].idxmax() == "micro"
        if lag == 1:
            check(3, first_count(o), "AUPRC micro first lag 1")
            nf_o, nf_n = 5 - first_count(o), 5 - first_count(n)
    add(sec, "AUPRC: micro has the highest mean in the reported seed at both lags; in two of five seeds another "
        "configuration is ahead", "5.1 text", "; ".join(old_t), "", "; ".join(new_t),
        "BREAKS" if not ok42 else ("HOLDS" if nf_n == nf_o else "CHANGES"),
        f"v2 {rel(OUT / 'window2011/fb06_window_2011.xlsx')} (A_six_model_means, auprc)",
        "The paper's 'two of the five seeds' is the lag-1 count.")

    def lr_dt(base):
        """Per lag: is the highest AUPRC cell (model x configuration) an LR cell and the lowest a DT cell; and per
        configuration the models with the highest and lowest AUPRC."""
        ok, txt = [], []
        for spec, lag in (("base_l1", 1), ("base_l2", 2)):
            a = per_model_bankyear(base, spec)
            a = a[a.model.isin(MODELS)].pivot(index="model", columns="config", values="auprc")[CONFIGS]
            st = a.stack()
            ok.append(st.idxmax()[0] == "logistic_regression" and st.idxmin()[0] == "decision_tree")
            txt.append(f"lag {lag}: max {st.idxmax()[0]} {st.max():.3f}, min {st.idxmin()[0]} {st.min():.3f}; per config "
                       + ", ".join(f"{AB[c]} {a[c].idxmax()}/{a[c].idxmin()}" for c in CONFIGS))
        return ok, "; ".join(txt)
    (lo, lt), (ln, lnt) = lr_dt(OLD), lr_dt(OUT)
    assert all(lo)
    add(sec, "AUPRC: LR reaches the highest values and DT the lowest (seed 42, both lags)", "5.1 text",
        lt, "", lnt, "HOLDS" if all(ln) else "BREAKS", srcA,
        "Read as: the highest AUPRC cell of each lag is an LR cell and the lowest a DT cell (per configuration given "
        "as highest/lowest model; in the old lag-2 integrated column RF was above LR).")

    def spread(base):
        return {s: float(bank_means(base, s).loc[42].max() - bank_means(base, s).loc[42].min())
                for s in ("base_l1", "ext_l1", "base_l2", "ext_l2")}
    so_, sn_ = spread(OLD), spread(OUT)
    check(0.12, max(so_.values()), "at most 0.12", tol=0.005)
    add(sec, "Differences between configurations remain modest: at most 0.12 between the best and the worst, every "
        "specification (seed 42, bank-year)", "5.2 H2 paragraph",
        ", ".join(f"{k} {v:.3f}" for k, v in so_.items()), ", ".join(f"{k} {v:.3f}" for k, v in sn_.items()), "",
        "HOLDS" if f"{max(sn_.values()):.2f}" == "0.12" else ("CHANGES" if max(sn_.values()) < 0.125 else "BREAKS"),
        f"v2 {rel(OUT / 'window2011/fb06_window_2011.xlsx')} (A_six_model_means, baseline_t1)",
        "Max over the four specifications, printed at two decimals.")
    o, n = bank_means(OLD, "base_l1", window="2010-12"), bank_means(OUT, "base_l1", window="2010-12")
    io_, in2 = int((o.integrated > o.macro).sum()), int((n.integrated > n.macro).sum())
    check(4, io_, "2010-12 int > mac")
    add(sec, "Lag 1 with 2010 included: micro first in every seed; integrated above macro in four (they change places "
        "in one)", "5.1 text, supp:main-2010 note", f"micro first {first_count(o)}/5, integrated > macro {io_}/5",
        orders(n).loc[42], f"micro first {first_count(n)}/5, integrated > macro {in2}/5",
        "BREAKS" if first_count(n) < 5 else ("HOLDS" if in2 == io_ else "CHANGES"),
        f"v2 {rel(OUT / 'window2011/fb06_window_2011.xlsx')} (A_six_model_means, window 2010-12)")
    ao, an = per_model_bankyear(OLD, "base_l1", window="2010-12"), per_model_bankyear(OUT, "base_l1", window="2010-12")
    src10 = f"v2 {rel(OUT / 'window2011/A_bankyear_per_model.csv')} (seed 42, window 2010-12)"
    for name, m in MS.items():
        grid_row(sec, f"supp:main-2010, {name}: AUROC AUPRC for micro, macro, integrated", "supplement",
                 SUPP_2010[name], t1_cells(ao, m), t1_cells(an, m), src10)
    mo_ = bank_means(OLD, "base_l1", window="2010-12"), bank_means(OLD, "base_l1", window="2010-12", metric="auprc")
    mn_ = bank_means(OUT, "base_l1", window="2010-12"), bank_means(OUT, "base_l1", window="2010-12", metric="auprc")
    grid_row(sec, "supp:main-2010, six-model mean: AUROC AUPRC for micro, macro, integrated", "supplement",
             SUPP_2010["Mean"], tuple(float(x.loc[42, c]) for c in CONFIGS for x in mo_),
             tuple(float(x.loc[42, c]) for c in CONFIGS for x in mn_), src10)
    lrnd = lambda a: tuple(float(a[a.model == "lr_no_dummies"].set_index("config").loc[c, "auroc"]) for c in CONFIGS)
    grid_row(sec, "supp:main-2010, LR without country dummies: AUROC micro, macro, integrated", "supplement",
             SUPP_2010_LRND, lrnd(ao), lrnd(an), src10)
    # Holm at the two-year lag and the LR sentence (5.1)
    bo, bn = fb07(OLD, "1_bootstrap_per_model"), fb07(OUT, "1_bootstrap_per_model")
    srcH = f"v2 {rel(OUT / 'fb07/fb07_open_checks.xlsx')} (1_bootstrap_per_model)"

    def holm2(b):
        x = b[(b.window == "2011-12") & (b.spec == "base_l2") & b.sig_holm]
        return x, x.seed.nunique()
    xo, so2 = holm2(bo)
    xn, sn2 = holm2(bn)
    check(1, len(xo), "Holm lag 2 count")
    check(1, so2, "Holm lag 2 seeds")
    desc = lambda x: "; ".join(f"seed {r.seed} {r.model} {r.comparison} {r.test_year}" for r in x.itertuples()) or "none"
    ok_h = (len(xn), sn2) == (1, 1)
    add(sec, "At the two-year lag a single difference survives Holm, in one seed", "5.1 text",
        desc(xo), "", f"{len(xn)} in {sn2} seeds: {desc(xn)}", "HOLDS" if ok_h else "BREAKS", srcH + ", column sig_holm",
        "" if ok_h else ("In v2 no difference survives Holm at the two-year lag in any seed." if len(xn) == 0
                         else "The count differs from 'a single difference, in one seed'."))

    def lr_only(b, spec):
        x = b[(b.window == "2011-12") & (b.spec == spec)]
        sig = x[x.sig_pos | x.sig_neg]
        every = sorted(m for m, g in sig.groupby("model") if g.seed.nunique() == 5)
        lr = sig[sig.model == "logistic_regression"]
        mi_in = lr[(lr.comparison == "integrated_vs_micro") & lr.sig_neg]
        one_year = bool(len(lr) == len(mi_in) and (mi_in.groupby("seed").size().reindex(SEED_ORDER) == 1).all())
        return every, one_year
    t_o, t_n, ok = [], [], True
    for spec, lag in (("base_l1", 1), ("base_l2", 2)):
        eo, yo = lr_only(bo, spec)
        en, yn = lr_only(bn, spec)
        assert eo == ["logistic_regression"] and yo, (spec, eo, yo)
        t_o.append(f"lag {lag}: models significant in every seed {', '.join(eo)}; LR micro > integrated in exactly one year per seed {yo}")
        t_n.append(f"lag {lag}: models significant in every seed {', '.join(en) or 'none'}; LR micro > integrated in exactly one year per seed {yn}")
        ok &= en == ["logistic_regression"] and yn
    add(sec, "LR is the only model with a significant difference in every seed: micro above integrated in one of the "
        "two test years, at both lags", "5.1 text", "; ".join(t_o), "", "; ".join(t_n), "HOLDS" if ok else "BREAKS",
        srcH + ", columns sig_pos and sig_neg (before Holm)")
    # no-skill AUPRC and the label facts behind the persistence paragraph
    po = old_persistence()[0].set_index(["lag", "year"])
    pn_, mn = v2_persistence()
    pn = pn_.set_index(["lag", "year"])
    keys = [(1, 2011), (1, 2012), (2, 2011), (2, 2012)]
    sh_o, sh_n = [po.loc[k, "crisis_share"] for k in keys], [pn.loc[k, "crisis_share"] for k in keys]
    band = lambda v: 0.255 <= v < 0.275
    assert all(band(v) for v in sh_o)
    f2 = lambda v: f"{v:.2f}"
    add(sec, "No-skill AUPRC (share of crisis bank-years) between 0.26 and 0.27 in each test year", "Table 1 note",
        cells(sh_o), cells(sh_n), "label-only (same in every seed)",
        "HOLDS" if [f2(v) for v in sh_o] == [f2(v) for v in sh_n] else ("CHANGES" if all(band(v) for v in sh_n) else "BREAKS"),
        "v2 computed from the v2 proba_store labels (seed-42 tree); old FB/outputs/fb09/fb09_section51.xlsx",
        "Order: lag 1 2011, lag 1 2012, lag 2 2011, lag 2 2012.")
    cyo = pd.read_excel(OLD / "fb02_persistence_and_cis.xlsx", sheet_name="persistence").set_index(["spec", "year"])
    cyn = pd.read_excel(OUT / "fb02_persistence_and_cis.xlsx", sheet_name="persistence").set_index(["spec", "year"])
    fact = lambda c: (int(c.loc[("Baseline lag 1 (11a)", 2011), "crisis"]), int(c.loc[("Baseline lag 1 (11a)", 2012), "crisis"]),
                      int(c.loc[("Baseline lag 2 (11c)", 2011), "exited"]))
    fo_, fn_ = fact(cyo), fact(cyn)
    assert fo_ == (10, 10, 6), fo_
    add(sec, "Ten countries in crisis in 2011 and 2012; six had left the crisis since 2009 (lag 2, 2011)", "5.1 text",
        f"crisis countries 2011 {fo_[0]}, 2012 {fo_[1]}; exited {fo_[2]}",
        f"crisis countries 2011 {fn_[0]}, 2012 {fn_[1]}; exited {fn_[2]}", "label-only",
        "HOLDS" if fn_ == fo_ else "BREAKS", f"v2 {rel(OUT / 'fb02_persistence_and_cis.xlsx')} (persistence)")
    check(0.320, po.loc[(2, 2011), "auprc_bankyear"], "persistence AUPRC lag 2 2011")
    add(sec, "Persistence benchmark AUPRC: 0.320 at lag 2 in 2011, 1.000 in the other test years", "Table 1",
        cells([po.loc[k, "auprc_bankyear"] for k in keys]), cells([pn.loc[k, "auprc_bankyear"] for k in keys]),
        "label-only (same in every seed)",
        num_verdict([po.loc[k, "auprc_bankyear"] for k in keys], [pn.loc[k, "auprc_bankyear"] for k in keys]),
        "v2 computed here with fb09's method (average_precision_score) on the v2 trees",
        "Order: lag 1 2011, lag 1 2012, lag 2 2011, lag 2 2012.")
    _, mo = old_persistence()
    for (lag, yr), pv in PERS_YEAR.items():
        six = lambda m: tuple(float(m[(m.seed == 42) & (m.lag == lag) & (m.year == yr) & (m.config == c)].auroc_six.iloc[0])
                              for c in CONFIGS)
        grid_row(sec, f"supp:persistence-year, lag {lag}, {yr}: six-model mean AUROC micro, macro, integrated; persistence",
                 "supplement", pv, six(mo) + (float(po.loc[(lag, yr), "auroc_bankyear"]),),
                 six(mn) + (float(pn.loc[(lag, yr), "auroc_bankyear"]),),
                 "v2 results_11a/11c_final.xlsx of the seed-42 tree and the persistence computed here")


def thresholds_per_model():
    sec = "L. Per-model thresholds: supp:threshold-models, appendix_loss and the 5.1 per-model text (final review additions)"
    srcB = f"v2 {rel(OUT / 'window2011/B_thresholds_per_model.csv')} (window 2011-12)"
    Bo = pd.read_csv(OLD / "window2011" / "B_thresholds_per_model.csv")
    Bn = pd.read_csv(OUT / "window2011" / "B_thresholds_per_model.csv")

    def sel(B, spec, alpha, seed=42):
        b = B[(B.window == "2011-12") & (B.spec == spec) & np.isclose(B.alpha, alpha)]
        return b[b.seed == seed] if seed is not None else b
    for spec, lag in (("base_l1", 1), ("base_l2", 2)):
        bo, bn = sel(Bo, spec, 0.8), sel(Bn, spec, 0.8)
        for name, m in MS.items():
            val = lambda b: tuple(float(b[(b.model == m) & (b.config == c)][k].iloc[0]) for c in CONFIGS for k in ("mr", "far", "L"))
            grid_row(sec, f"supp:threshold-models lag {lag}, {name}: MR FAR L0.8 for micro, macro, integrated",
                     "supplement", SUPP_T2[spec][name], val(bo), val(bn), srcB)

    def low(B, spec):
        b = sel(B, spec, 0.8, None).pivot_table(index=["model", "seed"], columns="config", values="L")
        c = (b.idxmin(axis=1) == "micro").groupby(level="model").sum()
        return sorted(k for k, v in MS.items() if c.get(v, 0) == 5), c
    for spec, lag, want in (("base_l1", 1, ["DT", "LGBM", "LR", "RF", "XGB"]), ("base_l2", 2, ["LR", "MLP"])):
        eo, co = low(Bo, spec)
        en, cn = low(Bn, spec)
        assert eo == want, (spec, eo)
        fmt = lambda c: ", ".join(f"{k} {int(c.get(v, 0))}/5" for k, v in MS.items())
        add(sec, f"Lag {lag}: micro has the lowest loss in every seed in {', '.join(want)}"
            + (" (five of the six models)" if lag == 1 else " (the lead rests on LR and the MLP)"),
            "5.1 text, supp:threshold-models note", fmt(co), "", fmt(cn), "HOLDS" if en == eo else "BREAKS", srcB,
            "" if en == eo else f"v2 models with micro lowest in every seed: {', '.join(en) or 'none'}.")

    def trees_int(B):
        b = sel(B, "base_l2", 0.8, None)
        b = b[b.model.isin(["decision_tree", "random_forest", "xgboost", "lightgbm"])]
        p_ = b.pivot_table(index=["model", "seed"], columns="config", values="L")
        low = p_.integrated <= p_[["micro", "macro"]].min(axis=1)
        strict = p_.integrated < p_[["micro", "macro"]].min(axis=1)
        return (int(low.sum()), int(strict.sum())), len(p_)
    ((to_, tos), n_t), ((tn_, tns), _) = trees_int(Bo), trees_int(Bn)
    assert to_ >= n_t / 3, to_
    add(sec, "Lag 2: in the tree-based models integrated often comes out with the lowest loss", "5.1 text",
        f"lowest or tied {to_}/{n_t}, strictly lowest {tos}/{n_t}", "", f"lowest or tied {tn_}/{n_t}, strictly lowest {tns}/{n_t}",
        "HOLDS" if (tn_, tns) == (to_, tos) else ("CHANGES" if tn_ >= n_t / 3 else "BREAKS"), srcB,
        "Counts over the 20 tree-model x seed fits (DT, RF, XGB, LGBM x five seeds); 'often' read as at least a third, "
        "ties included (the DT ties at always alarm).")

    def dt(B):
        res = {}
        for spec in ("base_l1", "base_l2"):
            b = sel(B, spec, 0.8, None)
            b = b[b.model == "decision_tree"].set_index(["seed", "config"])
            aa = (b.mr == 0) & (b.far == 1)
            res[spec] = {c: int(aa.xs(c, level="config").sum()) for c in CONFIGS}
        return res
    do, dn = dt(Bo), dt(Bn)
    want = {"base_l1": {"micro": 0, "macro": 5, "integrated": 5}, "base_l2": {"micro": 5, "macro": 5, "integrated": 5}}
    assert do == want, do
    fmt = lambda d: "; ".join(f"{s}: " + ", ".join(f"{AB[c]} {d[s][c]}/5" for c in CONFIGS) for s in d)
    add(sec, "DT reduces to always alarm for macro and integrated at both lags and for micro at lag 2, every seed",
        "5.1 footnote", fmt(do), "", fmt(dn), "HOLDS" if dn == want else "BREAKS", srcB,
        "Seeds in which the DT has MR 0 and FAR 1 (mean over 2011-2012).")
    fo, fn = [], []
    for spec in ("base_l1", "base_l2"):
        fo += list(tval(thresholds(OLD, spec), "far", 42).values)
        fn += list(tval(thresholds(OUT, spec), "far", 42).values)
    check(0.63, min(fo), "FAR min", tol=0.005)
    check(0.79, max(fo), "FAR max", tol=0.005)
    add(sec, "False alarm rates between 0.63 and 0.79 in the reported seed (Table 2, both lags)", "5.1 text",
        f"{min(fo):.3f}-{max(fo):.3f}", f"{min(fn):.3f}-{max(fn):.3f}", "",
        "HOLDS" if (f"{min(fn):.2f}", f"{max(fn):.2f}") == ("0.63", "0.79") else "CHANGES",
        f"v2 {rel(OUT / 'window2011/fb06_window_2011.xlsx')} (B_threshold_means)")
    for name in list(MS) + ["Mean"]:
        def val(B):
            res = []
            for c in CONFIGS:
                for a in (0.7, 0.8, 0.9):
                    b = sel(B, "base_l1", a)
                    b = b[b.config == c]
                    res.append(float(b.L.mean()) if name == "Mean" else float(b[b.model == MS[name]].L.iloc[0]))
            return tuple(res)
        grid_row(sec, f"appendix_loss, {name}: L0.7 L0.8 L0.9 for micro, macro, integrated (baseline lag 1)",
                 "appendix_loss", APP_LOSS[name], val(Bo), val(Bn), srcB)


def robustness_tables():
    sec = "M. Table 3 (tab:ablation) Panels A and B, supp:robust-all, supp:bootstrap-cy (final review additions)"
    src6 = f"v2 {rel(OUT / 'window2011/fb06_window_2011.xlsx')} (A_six_model_means)"
    sgn = lambda v: "+" if v > 0 else ("-" if v < 0 else "0")
    for spec, (full, mb, mm) in PANEL_A.items():
        o, n = bank_means(OLD, spec), bank_means(OUT, spec)
        check(full, o.loc[42, "integrated"], f"Panel A full {spec}")
        add(sec, f"Panel A {spec}: full model (integrated)", "Table 3 Panel A", f3(o.loc[42, "integrated"]),
            f3(n.loc[42, "integrated"]), rng(n.integrated),
            num_verdict([o.loc[42, "integrated"]], [n.loc[42, "integrated"]]), src6)
        for label, blk, pv in (("minus bank-level block (= macro)", "macro", mb), ("minus macroeconomic block (= micro)", "micro", mm)):
            do_, dn_ = o[blk] - o.integrated, n[blk] - n.integrated
            for v, w, what in zip(pv, (do_.loc[42], do_.min(), do_.max()), ("seed 42", "min", "max")):
                check(v, w, f"Panel A {spec} {blk} {what}")
            same_o = int((np.sign(do_) == np.sign(do_.loc[42])).sum())
            same_n = int((np.sign(dn_) == np.sign(do_.loc[42])).sum())
            flip = sgn(dn_.loc[42]) != sgn(do_.loc[42])
            if flip or (same_o == 5 and same_n < 5):
                v = "BREAKS"
            elif [f3(x) for x in (do_.loc[42], do_.min(), do_.max())] == [f3(x) for x in (dn_.loc[42], dn_.min(), dn_.max())]:
                v = "HOLDS"
            else:
                v = "CHANGES"
            add(sec, f"Panel A {spec}: {label}, seed 42 [range over seeds]", "Table 3 Panel A",
                f"{do_.loc[42]:+.3f} [{do_.min():+.3f}, {do_.max():+.3f}]", f"{dn_.loc[42]:+.3f}",
                f"[{dn_.min():+.3f}, {dn_.max():+.3f}]", v, src6,
                (f"Sign flips in seed 42 ({sgn(do_.loc[42])} to {sgn(dn_.loc[42])}). " if flip else "")
                + f"Seeds with the old seed-42 sign: old {same_o}/5, v2 {same_n}/5.")
    for spec, pv in MAIN_REF.items():
        o, n = bank_means(OLD, spec), bank_means(OUT, spec)
        grid_row(sec, f"Main reference {spec}: micro, macro, integrated (seed 42)", "supp:robust-all, 5.2 text", pv,
                 tuple(float(o.loc[42, c]) for c in CONFIGS), tuple(float(n.loc[42, c]) for c in CONFIGS), src6)
    o, n = bank_means(OLD, "ext_l2"), bank_means(OUT, "ext_l2")
    gap_o, gap_n = abs(o.loc[42, "macro"] - o.loc[42, "integrated"]), abs(n.loc[42, "macro"] - n.loc[42, "integrated"])
    sw_o, sw_n = int((o.macro > o.integrated).sum()), int((n.macro > n.integrated).sum())
    assert gap_o <= 0.01 and 0 < sw_o < 5
    add(sec, "Extended lag 2: macro and integrated lie within 0.01 of each other and change order with the seed",
        "5.2 Longer horizon", f"gap {gap_o:.3f}; macro above integrated in {sw_o}/5", f"gap {gap_n:.3f}",
        f"macro above integrated in {sw_n}/5", "HOLDS" if gap_n <= 0.01 and 0 < sw_n < 5 else "BREAKS", src6)
    ints_o, ints_n = [], []
    for spec, pv in ONSET.items():
        o, n = bank_means(OLD, spec, variant="rt1"), bank_means(OUT, spec, variant="rt1")
        grid_row(sec, f"Onset years excluded {spec}: micro, macro, integrated (seed 42)", "Table 3 Panel B, supp:robust-all",
                 pv, tuple(float(o.loc[42, c]) for c in CONFIGS), tuple(float(n.loc[42, c]) for c in CONFIGS),
                 src6 + " variant rt1", new5=f"integrated first {first_count(n, 'integrated')}/5 ({order_summary(n)})")
        ints_o.append(o.loc[42, "integrated"])
        ints_n.append(n.loc[42, "integrated"])
    check(0.870, min(ints_o), "onset int min")
    check(0.899, max(ints_o), "onset int max")
    add(sec, "Onset excluded: integrated mean AUROCs between 0.870 and 0.899 (seed 42, four specifications)", "5.2 text",
        f"{min(ints_o):.3f}-{max(ints_o):.3f}", f"{min(ints_n):.3f}-{max(ints_n):.3f}", "",
        num_verdict([min(ints_o), max(ints_o)], [min(ints_n), max(ints_n)]), src6 + " variant rt1",
        "The paper attaches these levels to 'integrated ranks first', which BREAKS in section A.")
    srcC = f"v2 {rel(OUT / 'window2011/C_countryyear_per_model_year.csv')}"
    for spec in ("base_l1", "base_l2", "ext_l1", "ext_l2"):
        o, n = country_means(OLD, spec), country_means(OUT, spec)
        if spec in CY:
            grid_row(sec, f"Country-year scoring {spec}: micro, macro, integrated (seed 42)",
                     "Table 3 Panel B, supp:robust-all", CY[spec], tuple(float(o.loc[42, c]) for c in CONFIGS),
                     tuple(float(n.loc[42, c]) for c in CONFIGS), srcC)
        fo_, fn_ = first_count(o), first_count(n)
        oo, on = count(o, "mi > in > ma"), count(n, "mi > in > ma")
        v = "BREAKS" if (fo_ == 5 and fn_ < 5) or (oo == 5 and on < 5) else ("HOLDS" if (fo_, oo) == (fn_, on) else "CHANGES")
        add(sec, f"Country-year scoring {spec}: ordering over five seeds (printed column)", "Table 3 Panel B, supp:robust-all",
            f"micro first {fo_}/5; mi > in > ma {oo}/5", orders(n).loc[42], f"micro first {fn_}/5; mi > in > ma {on}/5",
            v, srcC)
    co, cn = fb07(OLD, "3_country_model"), fb07(OUT, "3_country_model")
    ce = lambda c: c[(c.window == "2011-12") & (c.spec == "ext_l1") & (c.models == "six")].set_index("seed")
    check(0.774, ce(co).loc[42, "country_model"], "country model ext")
    add(sec, "Country-level macro model, extended set: 0.774 (seed 42)", "supp:robust-all",
        f3(ce(co).loc[42, "country_model"]), f3(ce(cn).loc[42, "country_model"]), rng(ce(cn).country_model),
        num_verdict([ce(co).loc[42, "country_model"]], [ce(cn).loc[42, "country_model"]]),
        f"v2 {rel(OUT / 'fb07/fb07_open_checks.xlsx')} (3_country_model)")
    bo_, bn_ = boot(OLD), boot(OUT)
    for spec, rows in BOOT_CY.items():
        vo, vn = [], []
        for d, pv in zip(("micro - integrated", "micro - macro", "integrated - macro"), rows):
            go = bo_[(bo_.spec == spec) & (bo_["diff"] == d)].set_index("seed")
            gn = bn_[(bn_.spec == spec) & (bn_["diff"] == d)].set_index("seed")
            for v_, w in zip(pv, (go.loc[42, "point"], go.loc[42, "lo"], go.loc[42, "hi"], int(go.excludes_zero.sum()))):
                check(v_, w, f"boot {spec} {d}")
            vo.append((go.loc[42, "point"], go.loc[42, "lo"], go.loc[42, "hi"], int(go.excludes_zero.sum())))
            vn.append((gn.loc[42, "point"], gn.loc[42, "lo"], gn.loc[42, "hi"], int(gn.excludes_zero.sum())))
        t = lambda v: "; ".join(f"{a:+.3f} [{b:+.3f}, {c:+.3f}] {k}/5" for a, b, c, k in v)
        cnt_break = any(o_[3] == 5 and n_[3] < 5 for o_, n_ in zip(vo, vn))
        add(sec, f"supp:bootstrap-cy {spec}: mi-in, mi-ma, in-ma (seed 42 [95% interval], seeds excluding zero)",
            "supplement", t(vo), t(vn), "", "HOLDS" if t(vo) == t(vn) else ("BREAKS" if cnt_break else "CHANGES"),
            f"v2 {rel(OUT / 'window2011/fb06_window_2011.xlsx')} (C_bootstrap_2011_12)")
    o, n = eqw_2011(OLD_EQW), eqw_2011(MAIN / "outputs/eqweight/eqw_scores.xlsx")
    srcE = f"v2 {rel(MAIN / 'outputs/eqweight/eqw_scores.xlsx')} (per_year, 2011-2012, run eqw1)"
    grid_row(sec, "Equal weights, extended lag 1: micro, macro, integrated (seed 42)", "supp:robust-all",
             (0.953, 0.840, 0.862), tuple(float(o.loc[("11b", 42, "eqw1"), c]) for c in CONFIGS),
             tuple(float(n.loc[("11b", 42, "eqw1"), c]) for c in CONFIGS), srcE)

    def eqw_nolr(path):
        r = pd.read_excel(path, sheet_name="per_year")
        r = r[r.year.isin([2011, 2012]) & r.model.isin(MODELS[1:])]
        pm = r.groupby(["nb", "seed", "run", "config", "model"]).per_country.mean()
        assert (pm.groupby(["nb", "seed", "run", "config"]).size() == 5).all()
        return pm.groupby(["nb", "seed", "run", "config"]).mean().unstack("config")[CONFIGS]
    no, nn = eqw_nolr(OLD_EQW), eqw_nolr(MAIN / "outputs/eqweight/eqw_scores.xlsx")
    for nb in ("11a", "11b"):
        txt_o, txt_n, ok = [], [], True
        for tag, a, b in (("six", o, n), ("without LR", no, nn)):
            xa, xb = a.xs((nb, "eqw1"), level=["nb", "run"]), b.xs((nb, "eqw1"), level=["nb", "run"])
            txt_o.append(f"{tag} {count(xa, 'mi > in > ma')}/5")
            txt_n.append(f"{tag} {count(xb, 'mi > in > ma')}/5 ({order_summary(xb)})")
            assert count(xa, "mi > in > ma") == 5, (nb, tag)
            ok &= count(xb, "mi > in > ma") == 5
        add(sec, f"Equal weights {nb}: mi > in > ma in every seed, with and without LR (2011-2012)",
            "Table 3 Panel B, supp:robust-all (19_*.md)", "; ".join(txt_o), "", "; ".join(txt_n),
            "HOLDS" if ok else "BREAKS", srcE,
            "" if ok else "The paper prints only the six-model ordering (5/5, section G); the without-LR ordering is "
            "the claim of 19_*.md.")


def precrisis_text():
    sec = "N. Before the onset (Table 3 Panel B, 5.2 text) and appendix_indicators (final review additions)"
    po_path = MAIN / "outputs/precrisis_pre_v2/evaluation_lag1.xlsx"
    pn_path = MAIN / "outputs/precrisis/evaluation_lag1.xlsx"
    (ro, so), (rn, sn) = precrisis(po_path), precrisis(pn_path)
    src = f"v2 {rel(pn_path)}"
    g = lambda s, yr: s[s.year == yr].pivot(index="seed", columns="dataset", values="auroc")[CONFIGS]
    o7, n7 = g(so, 2007), g(sn, 2007)
    grid_row(sec, "Before the onset, 2007: micro, macro, integrated (seed 42)", "Table 3 Panel B",
             (0.778, 0.664, 0.685), tuple(float(o7.loc[42, c]) for c in CONFIGS),
             tuple(float(n7.loc[42, c]) for c in CONFIGS), src + " (per_seed_year)")
    add(sec, "Before the onset, 2007: micro first in every seed", "Table 3 Panel B", f"{first_count(o7)}/5",
        n7.loc[42].idxmax(), f"{first_count(n7)}/5 ({order_summary(n7)})",
        count_verdict(first_count(o7), first_count(n7)), src + " (per_seed_year)")
    WEST = {"AUT", "BEL", "DNK", "FIN", "FRA", "DEU", "GRC", "IRL", "ITA", "LUX", "NLD", "PRT", "ESP", "SWE"}

    def region(path):
        c = pd.read_excel(path, sheet_name="country_year_scores")
        c = c[c.year == 2007].drop_duplicates("held_out")
        return roc_auc_score(c.crisis_country, c.held_out.isin(WEST).astype(int))
    rgo, rgn = region(po_path), region(pn_path)
    check(0.851, rgo, "region rule 2007")
    add(sec, "Region rule before the onset: AUROC 0.851 in 2007", "Table 3 Panel B, 5.2 text", f3(rgo), f3(rgn),
        "label-only", num_verdict([rgo], [rgn]), src + " (country_year_scores, recomputed from the held-out labels)")
    r7o, r7n = ro[ro.year == 2007].set_index("dataset"), rn[rn.year == 2007].set_index("dataset")
    check(0.785, r7o.loc["micro", "auroc_mean"], "precrisis micro mean")
    add(sec, "Before the onset: micro 0.785 in 2007 on average over the five seeds", "5.2 text",
        f3(r7o.loc["micro", "auroc_mean"]), "", f3(r7n.loc["micro", "auroc_mean"]),
        num_verdict([r7o.loc["micro", "auroc_mean"]], [r7n.loc["micro", "auroc_mean"]]), src + " (rules)")
    aro = [r7o.loc[c, "auroc_mean"] for c in ("integrated", "macro")]
    arn = [r7n.loc[c, "auroc_mean"] for c in ("integrated", "macro")]
    near = lambda vs: all(abs(v - 0.65) <= 0.025 for v in vs)
    assert near(aro)
    add(sec, "Before the onset: integrated and macro stay around 0.65 in 2007 (five-seed mean)", "5.2 text",
        " / ".join(f3(v) for v in aro), "", " / ".join(f3(v) for v in arn),
        ("HOLDS" if [f"{v:.2f}" for v in aro] == [f"{v:.2f}" for v in arn] else "CHANGES") if near(arn) else "BREAKS",
        src + " (rules)", "'Around 0.65' read as 0.625-0.675.")
    r6o, r6n = ro[ro.year == 2006].set_index("dataset"), rn[rn.year == 2006].set_index("dataset")
    sim = lambda r6, r7: all(r6.loc[c, "auroc_mean"] <= r7.loc[c, "auroc_mean"] and
                             r7.loc[c, "auroc_mean"] - r6.loc[c, "auroc_mean"] <= 0.05 for c in CONFIGS)
    assert sim(r6o, r7o)
    t6 = lambda r6, r7: ", ".join(f"{AB[c]} {r6.loc[c, 'auroc_mean']:.3f} vs {r7.loc[c, 'auroc_mean']:.3f}" for c in CONFIGS)
    add(sec, "Before the onset: 2006 gives similar, slightly lower values than 2007 (five-seed means)", "5.2 text",
        t6(r6o, r7o), "", t6(r6n, r7n), "HOLDS" if sim(r6n, r7n) else "BREAKS", src + " (rules)",
        "'Similar, slightly lower' read as 2006 at or below 2007 by at most 0.05, every configuration.")
    b42 = lambda s: s[(s.seed == 42) & (s.year == 2007) & (s.dataset == "micro")].iloc[0]
    bo_, bn_ = b42(so), b42(sn)
    check(0.598, bo_.ci_lo, "precrisis ci lo")
    check(0.917, bo_.ci_hi, "precrisis ci hi")
    add(sec, "Before the onset: bootstrap interval 0.598 to 0.917 for micro in the reported seed", "5.2 text",
        f"{bo_.ci_lo:.3f}-{bo_.ci_hi:.3f}", f"{bn_.ci_lo:.3f}-{bn_.ci_hi:.3f}", "",
        num_verdict([bo_.ci_lo, bo_.ci_hi], [bn_.ci_lo, bn_.ci_hi]), src + " (per_seed_year)")
    ce = lambda s: s[s.year == 2007].pivot(index="seed", columns="dataset", values="auroc_cee")[CONFIGS]
    ao, an = ce(so), ce(sn)
    mo_ = {c: int((ao[c] < 0.5).sum()) for c in ("macro", "integrated")}
    mn_ = {c: int((an[c] < 0.5).sum()) for c in ("macro", "integrated")}
    assert all(v >= 3 for v in mo_.values())
    add(sec, "Within CEE, macro and integrated rank the crisis countries below the others in most seeds (2007)",
        "5.2 text", ", ".join(f"{AB[c]} below 0.5 in {v}/5" for c, v in mo_.items()), "",
        ", ".join(f"{AB[c]} below 0.5 in {v}/5" for c, v in mn_.items()),
        ("HOLDS" if mn_ == mo_ else "CHANGES") if all(v >= 3 for v in mn_.values()) else "BREAKS",
        src + " (per_seed_year, auroc_cee)")
    nb = lambda p: int(pd.read_excel(p, sheet_name="country_year_scores").query(
        "seed == 42 and dataset == 'micro' and model == 'mlp'").n_banks.sum())
    LOCO_BANKYEARS.update(old=nb(po_path), v2=nb(pn_path))

    # appendix_indicators: the lag-1 column is the 2010-2012 window of fb21, the lag-2 column 11c (2011-2012)
    def dirtxt(r):
        up, dn = int(r.seeds_up), int(r.seeds_down)
        if up and not dn:
            return "+" if up == 5 else f"+ ({up}/5)"
        if dn and not up:
            return "-" if dn == 5 else f"- ({dn}/5)"
        return "none" if not up and not dn else f"+{up}/-{dn}"

    def entry(df, spec, feat):
        r = df[(df.spec == spec) & (df.feature == feat)].iloc[0]
        rk = f"{r.rank_min}" if r.rank_min == r.rank_max else f"{r.rank_min}-{r.rank_max}"
        return (rk, f"{r.share_min:.1f}-{r.share_max:.1f}", dirtxt(r))
    for lag, spec, fname in ((1, "11a", "fb21_direction_2010-12.csv"), (2, "11c", "fb21_direction_2011-12.csv")):
        do, dn = pd.read_csv(OLD / fname), pd.read_csv(OUT / fname)
        diffs = []
        for feat, pv in APP_IND.items():
            eo, en = entry(do, spec, feat), entry(dn, spec, feat)
            assert eo == pv[lag - 1], (lag, feat, eo, pv[lag - 1])
            if eo != en:
                diffs.append(f"{feat} {' / '.join(eo)} -> {' / '.join(en)}")
        add(sec, f"appendix_indicators, lag {lag} column (rank, share %, direction; 15 indicators)",
            "appendix_indicators", "matches the printed table (asserted per indicator)", "",
            f"{15 - len(diffs)}/15 indicators unchanged", "HOLDS" if not diffs else "CHANGES",
            f"v2 {rel(OUT / fname)} (spec {spec})", ("Changed (old -> v2): " + "; ".join(diffs)) if diffs else "")
    d10o, d10n = pd.read_csv(OLD / "fb21_direction_2010-12.csv"), pd.read_csv(OUT / "fb21_direction_2010-12.csv")
    top = lambda d: set(d[(d.spec == "11a") & (d.rank_max <= 3)].feature)
    want = {"l_assets", "p_roe", "p_roa"}
    assert top(d10o) == want
    srcI = f"v2 {rel(OUT / 'fb21_direction_2010-12.csv')}"
    sh = lambda d: d[(d.spec == "11a") & d.feature.isin(want)]
    shr = lambda d: f"{sh(d).share_min.min():.1f}-{sh(d).share_max.max():.1f}%"
    add(sec, "Lag 1 (printed from 2010-2012): log total assets, ROE and ROA are the top three in every seed, each about 12%",
        "5.3 text, appendix_indicators", f"top three in every seed: {', '.join(sorted(top(d10o)))}; shares {shr(d10o)}", "",
        f"in the top three in every seed: {', '.join(sorted(top(d10n))) or 'none'}; shares of the printed three {shr(d10n)}",
        "BREAKS" if top(d10n) != want else ("HOLDS" if shr(d10n) == shr(d10o) else "CHANGES"), srcI,
        "Section F tests the brief's guardrail on 2011-2012 (old top three there: assets, ROA, NIM); the paper prints "
        "the 2010-2012 ranking.")
    dirs = {"l_assets": "+", "p_roe": "-", "p_roa": "-"}
    eo = {f: entry(d10o, "11a", f)[2] for f in dirs}
    en = {f: entry(d10n, "11a", f)[2] for f in dirs}
    assert eo == dirs
    add(sec, "Lag 1 (2010-2012): larger banks higher risk; higher ROE or ROA lower risk, every seed",
        "5.3 text, appendix_indicators", ", ".join(f"{k} {v}" for k, v in eo.items()), "",
        ", ".join(f"{k} {v}" for k, v in en.items()), "HOLDS" if en == eo else "BREAKS", srcI)
    nim_o, nim_n = entry(d10o, "11a", "p_nim"), entry(d10n, "11a", "p_nim")
    add(sec, "Lag 1 (2010-2012): NIM ranks fourth in every seed; its direction holds in three of five",
        "5.3 text, appendix_indicators", f"rank {nim_o[0]}, direction {nim_o[2]}", "",
        f"rank {nim_n[0]}, direction {nim_n[2]}",
        "HOLDS" if (nim_n[0], nim_n[2]) == (nim_o[0], nim_o[2]) else ("BREAKS" if nim_n[0] != "4" else "CHANGES"), srcI)


def coverage_banks():
    sec = "I. ORBIS coverage (3.1, supp:coverage), balance-sheet years 2009-2011, lag-1 sample"

    def banks(base):
        lo = pd.read_excel(base / "fb08" / "fb08_orbis_assets.xlsx", sheet_name="lag1_long")
        return lo[lo.year.between(2009, 2011)].groupby("country_iso").n_with_assets.mean()
    bo, bn = banks(OLD), banks(OUT)
    csv = pd.read_csv(OLD / "fb08/supp_coverage_table_data.csv").set_index("country_iso").banks.dropna()
    assert np.allclose(csv, bo.reindex(csv.index)), "banks method does not reproduce supp_coverage_table_data.csv"
    so = coverage(OLD)[0]
    for k, (nb_, cv) in COV_BANKS.items():
        assert int(round(bo[k])) == nb_, (k, bo[k])
        if cv is not None:
            check(cv, so[k], f"coverage {k}", tol=0.005)
    ch = [k for k in COV_BANKS if int(round(bo[k])) != int(round(bn[k]))]
    add(sec, "Per-country banks column of supp:coverage (mean sample banks reporting total assets, 2009-2011)",
        "supplement", "matches the printed table (asserted, banks and coverage)", "", f"{25 - len(ch)}/25 unchanged",
        "HOLDS" if not ch else "CHANGES",
        f"v2 {rel(OUT / 'fb08/fb08_orbis_assets.xlsx')} (lag1_long, n_with_assets)",
        ("Changed: " + ", ".join(f"{k} {bo[k]:.0f} -> {bn[k]:.0f}" for k in ch)) if ch else "")


def not_found():
    sec = "O. Printed numbers without a v2 counterpart"
    add(sec, "Crisis definition (Reinhart and Rogoff): matched sample 2,072 bank-years in 13 countries; 0.800 / 0.760 / "
        "0.773 against the L&V reference 0.726 / 0.676 / 0.704; micro first 5/5, mi > in > ma 2/5; scores differ by at "
        "most 0.05; extended 0.788 / 0.786 / 0.800 (0.692 / 0.742 / 0.709), ordering in 1/5; crisis share 71%",
        "5.2, Table 3 Panel B, supp:robust-all", "old R&R runs (FB/21_rr_five_seeds.md)", "", "", "NOT FOUND",
        "checked: FB/outputs/v2 (no R&R output), tools/paper_v2 (no R&R script), outputs/ of the five v2 trees",
        "The R&R check is outside the v2 downstream spec (fb02-fb08, fb15, fb19, fb21, fb23, eqw, LOCO) and was not rerun "
        "on v2 data, so these numbers are unverified for v2.")
    add(sec, "Sample composition (supp:sample-composition) and between-country shares (supp:between-country)",
        "supplement", "descriptive tables of the main pipeline", "", "", "NOT FOUND",
        "checked: FB/outputs/v2 and tools/paper_v2 (no script produces them); the seed-42 tree's outputs/tables "
        "(see the stale-file list)",
        "No feedback-round script produces them; their source files in outputs/tables are not regenerated for v2.")


# ---------------------------------------------------------------------------------------------- stale files
def stale_files():
    def h(p):
        return hashlib.sha256(p.read_bytes()).hexdigest()
    old_dir, new_dir = OLD_TREE / "outputs" / "tables", MAIN / "outputs" / "tables"
    same = []
    for p in sorted(new_dir.rglob("*")):
        if not p.is_file():
            continue
        q = old_dir / p.relative_to(new_dir)
        if q.is_file() and q.stat().st_size == p.stat().st_size and h(p) == h(q):
            same.append(p.relative_to(new_dir).as_posix())
    readers = {}
    scan = sorted((MAIN / "tools" / "paper_v2").glob("*.py"))
    scan += sorted((MAIN / "tools").glob("*.py"))
    def code_lines(f):
        """Lines outside the module docstring, with comments removed."""
        t = f.read_text(encoding="utf-8", errors="ignore")
        if t.lstrip().startswith(('"""', 'r"""')):
            t = t.split('"""', 2)[2]
        return [ln.split(" #")[0] for ln in t.splitlines() if not ln.lstrip().startswith("#")]
    writes = re.compile(r"to_csv|to_excel|ExcelWriter|^\s*out\s*=")
    for name in same:
        stem = Path(name).name
        hits = []
        for f in scan:
            if f.name == Path(__file__).name:
                continue
            found = [ln for ln in code_lines(f)
                     if stem in ln or (stem.startswith("panel_index") and "outputs/tables/panel_index_" in ln)]
            if found:
                kind = "writes" if any(writes.search(ln) for ln in found) else "reads"
                hits.append(f"{f.relative_to(MAIN).as_posix()} ({kind})")
        readers[name] = hits
    return same, readers


# ---------------------------------------------------------------------------------------------- report
def md_table(df, cols, heads):
    esc = lambda s: str(s).replace("|", "/").replace("\n", " ")
    out_ = ["| " + " | ".join(heads) + " |", "|" + "---|" * len(heads)]
    for _, r in df.iterrows():
        out_.append("| " + " | ".join(esc(r[c]) for c in cols) + " |")
    return "\n".join(out_)


def main():
    guardrails_main()
    guardrails_persistence()
    guardrails_loss()
    guardrails_holm()
    guardrails_granularity()
    guardrails_attribution()
    guardrails_eqw()
    guardrails_precrisis()
    guardrails_coverage()
    coverage_banks()
    loss_2010_12()
    table1_and_text()
    thresholds_per_model()
    robustness_tables()
    precrisis_text()
    not_found()
    df = pd.DataFrame(ROWS)
    same, readers = stale_files()
    counts = df.verdict.value_counts().to_dict()
    bn_ = boot(OUT)
    im_n = int(bn_[bn_["diff"] == "integrated - macro"].excludes_zero.sum())
    fb15 = (OUT / "fb15_granularity_claims.txt").read_text(encoding="utf-8")
    n_fail = fb15.count("[FAIL]")
    so_ = pd.read_excel(MAIN / "outputs/precrisis_pre_v2/evaluation_lag1.xlsx", sheet_name="per_seed_year")
    cee_o = so_[(so_.year == 2007) & (so_.dataset == "micro")].auroc_cee

    L = ["# v2 downstream: old vs v2 comparison", "",
         "Built by `tools/paper_v2/compare_old_v2.py` (branch v2-downstream). Every v2 value is read from the v2 outputs "
         "named in the Source column; every old value is recomputed from the old outputs with the same code and checked "
         "against the number quoted in the claim-check notes (the script stops on a mismatch).", "",
         "Verdicts: **HOLDS** = same number to the paper's precision, or the same claim; **CHANGES** = the claim survives, "
         "the number differs; **BREAKS** = the claim is no longer true.", "",
         "Seed 42 is the reported seed. 'v2 five seeds' gives the range or count over seeds 42, 7, 13, 27, 99 (or the "
         "five-seed mean where stated). mi = micro, ma = macro, in = integrated. Window 2011-2012 unless stated.", "",
         f"Counts: HOLDS {counts.get('HOLDS', 0)}, CHANGES {counts.get('CHANGES', 0)}, BREAKS {counts.get('BREAKS', 0)}"
         + (f", NOT FOUND {counts['NOT FOUND']}" if counts.get("NOT FOUND") else "") + ".", "",
         "## Summary: every BREAKS and CHANGES", ""]
    for v in ("BREAKS", "CHANGES"):
        L.append(f"### {v}")
        L.append("")
        for _, r in df[df.verdict == v].iterrows():
            nv = r.v2_42 if r.v2_42 else r.v2_5
            if not r.old and not nv:
                L.append(f"- [{r.section.split('.')[0]}] {r.claim}: {r.note}")
                continue
            L.append(f"- [{r.section.split('.')[0]}] {r.claim}: old {r.old}; v2 {nv}" + (f" ({r.v2_5})" if r.v2_42 and r.v2_5 else "") + ".")
        L.append("")
    L += ["## Claims by section", ""]
    for sec, g in df.groupby("section", sort=False):
        L += [f"### {sec}", "", md_table(g, ["claim", "where", "old", "v2_42", "v2_5", "verdict", "source", "note"],
                                          ["Claim", "Where", "Old", "v2 seed 42", "v2 five seeds", "Verdict", "Source", "Note"]), ""]
    L += ["## Notes on sources and judgment calls", "",
          "- **Equal weights.** The paper's 0.946 / 0.790 / 0.818 are the baseline set (11a), run `eqw1`, seed 42, "
          "country-year AUROC, six-model mean over 2011-2012 (scripts/fb12_eqw_2011.py applied to the 2010-2012 per-year "
          "scores of 19_equal_countryyear_weights.md). The v2 value applies the same filter to the v2 `eqw_scores.xlsx`. "
          "Check built in: the v2 `published` run on 2011-2012 equals the v2 country-year scoring of fb06 exactly.",
          "- **Equal weights, 'missing 9'.** In the reproduction table of the eqw log every (spec, seed) has 99 stored "
          "windows in the published prediction store against 90 in the `eqw0` rerun. The 9 missing keys are the "
          "`lr_no_dummies` diagnostic (LR without country dummies) for micro, macro and integrated in 2010, 2011 and 2012 "
          "(3 x 3 = 9). That diagnostic is not part of the eqw scoring and the eqw runner does not refit it; all 90 "
          "scored windows reproduce exactly (labels equal, max abs difference 0). Same as in 19_*.md ('nine more keys').",
          "- **Pre-crisis.** The v2 evaluation in the seed-42 tree reads all five v2 trees (`ROOTS` in "
          "tools/precrisis_evaluate.py); every tree's `outputs/precrisis/lag1` holds 50 fold files written on "
          "06-12-2026, none byte-identical to the moved-aside old copy. Old values come from "
          "`outputs/precrisis_pre_v2/evaluation_lag1.xlsx` (equal to the 23-09 result: micro 2007 AUROC 0.766-0.807, "
          f"CEE {cee_o.min():.3f}-{cee_o.max():.3f}). Rule 1 = 2007 AUROC above 0.851 in all five seeds (point estimate); rule 2 (supporting) = "
          "AUROC within the 11 CEE countries, read here as 'above 0.5 in every seed', the reading behind the old claim. "
          f"The v2 LOCO panel has fewer bank-years ({LOCO_BANKYEARS['v2']:,} against {LOCO_BANKYEARS['old']:,}; sum of "
          "n_banks over the held-out country-years of one seed, configuration and model).",
          "- **Persistence (bank-year).** No v2 script recomputes fb09's bank-year benchmark, so this script does it "
          "with fb09's method on the v2 trees (labels from the stored prediction store, country from the v2 "
          "`me_merged_*` panels, never from the stale `outputs/tables/panel_index_*` copies).",
          "- **Main pipeline.** Seed 42 values from fb06 (A_six_model_means); five-seed means from "
          "`outputs/compare/v2-five-seed-2011-12.csv`, asserted equal (to 0.001) to the mean of the fb06 per-seed values.",
          "- **Coverage.** The paper's numbers are the mean of `coverage_all` over 2009-2011 per country (lag-1 sample), "
          "then the median over countries; this reproduces `outputs/fb08/supp_coverage_table_data.csv` exactly.",
          "- **'At most 8%'.** Pooled per seed over the four specifications (48 = 4 x 6 models x 2 regimes), p < 0.05, "
          "11a/11b on 2010-2012 (the regime split stays on 2010-2012) and 11c/11d on 2011-2012. On the old fb19 output "
          "this reproduces 4/48 for seed 42.",
          "- **Section J** checks the 09_*.md claims on their own window (2010-2012). The paper now uses 2011-2012 "
          "(sections A-C); J is listed for completeness.",
          f"- **fb15 v2 [FAIL] lines.** `fb15_granularity_claims.txt` reports {n_fail} FAIL line(s); the claim 'integrated "
          f"vs macro excludes zero in 5 of 20' gives {im_n} of 20 in v2. It is reported in section E.",
          "- **Sections K-O (final review).** Every number printed in 05_results.tex, supplement.tex, appendix_loss.tex "
          "and appendix_indicators.tex that comes from the feedback-round outputs (fb02-fb08, fb15, fb19, fb21, fb23, "
          "eqw, LOCO) and was not yet a row. Each printed value is transcribed into the script and asserted against the "
          "old outputs; the per-model tables are one row per model. The lag-1 column of appendix_indicators and the 5.3 "
          "sentence on the top three indicators use the 2010-2012 window (fb21_direction_2010-12.csv), not 2011-2012. "
          "Numbers whose source is outside this branch are listed in section O as NOT FOUND.",
          "- **Row alignment.** fb02_v2, fb06_v2, tools/eqw_score.py and the bank-year persistence here assert that the "
          "panel's country sequence for each test year equals `outputs/results/<nb>/test_ids.parquet` of the seed tree "
          "whose predictions are scored (`v2paths.check_test_rows`).", ""]
    L += ["## Stale files in outputs/tables", "",
          f"Files in `{MAIN.as_posix()}/outputs/tables` that are byte-identical (SHA-256) to the same file in the old "
          "seed-42 repository's `outputs/tables`. They were not regenerated for v2 and must never be read as v2 values. "
          "'Used by' lists every script under `tools/paper_v2/` and `tools/` whose code (docstrings and comments "
          "excluded) names the file, and whether that line reads or writes it.", "",
          "| File | Used by |", "|---|---|"]
    for name in same:
        L.append(f"| {name} | {', '.join(readers[name]) if readers[name] else 'none'} |")
    L += ["", "Notes: `tools/paper_v2/fb21_v2.py` reads `indicator_check_micro.csv` only for an informational, "
          "non-asserting compare (its docstring says the file is stale). `tools/paper_v2/fb06_v2.py` no longer falls "
          "back to `panel_index_<kind>.parquet`; it raises if `data/engineered/parquet_saves/me_merged_<kind>.parquet` "
          "is missing. `tools/eqw_score.py` names the stale "
          "panel index only in a comment and reads the v2 `me_merged_<kind>` panels (commit a31846f). The other "
          "`tools/*.py` hits are the original pipeline tools that produced these files (`indicator_check.py` and "
          "`bump_seed_check.py` write to the old repository; `granularity_all_configs.py` and "
          "`region_benchmark_testyears.py` read the stale panel index and write the stale xlsx). None of them is part "
          "of the v2 downstream run, and no v2 value in this report comes from any file in this list.", ""]
    report = "\n".join(L)
    assert "—" not in report and "–" not in report, "no em or en dashes in the report"
    out("REPORT_v2_downstream.md").write_text(report, encoding="utf-8")
    print(f"written {out('REPORT_v2_downstream.md')}")
    print("verdicts:", counts)
    print("stale files:", len(same))


if __name__ == "__main__":
    main()
