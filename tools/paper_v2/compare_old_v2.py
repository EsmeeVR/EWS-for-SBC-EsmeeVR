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
from sklearn.metrics import roc_auc_score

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
            s = lab.reindex(pd.MultiIndex.from_arrays([c, [yr - lag] * len(c)])).to_numpy().astype(float)
            assert not np.isnan(s).any()
            assert (lab.reindex(pd.MultiIndex.from_arrays([c, [yr] * len(c)])).to_numpy() == y).all()
            pers.append({"lag": lag, "year": yr, "bank_years": len(y), "auroc_bankyear": roc_auc_score(y, s)})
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
            "" if nc == 5 else "Micro is still first in every seed; integrated vs macro now depends on the seed.")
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
    add(sec, "Persistence benchmark at lag 2 in 2011 (bank-year AUROC)", "5.1",
        f3(po.loc[(2, 2011)]), f3(pn.loc[(2, 2011)]), "label-only (same in every seed)",
        num_verdict([po.loc[(2, 2011)]], [pn.loc[(2, 2011)]]), src,
        "Country-year values (0.8 / 1.0) are unchanged: " + rel(OUT / "fb02_persistence_and_cis.txt"))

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
            "" if ok else "Macro is below always alarm in at least one seed (seed 42 included if its L < 0.200).")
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
    add(sec, "Per model the loss does not fall with alpha in every fit on 2011-2012 (caption cannot say 'every model')",
        "appendix_loss caption", per_fit(pf_o), "", per_fit(pf_n), "HOLDS", f"v2 {rel(OUT / 'fb07/fb07_open_checks.xlsx')} (2_loss_by_alpha)",
        "Still not every fit, so the caption must stay at the level of six-model means.")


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
        "'Cannot be told apart in most seeds and specifications' still holds; the count changes.")
    # country model, region rule
    co, cn = fb07(OLD, "3_country_model"), fb07(OUT, "3_country_model")
    sel = lambda c, m: c[(c.window == "2011-12") & (c.spec == "base_l1") & (c.models == m)].set_index("seed")
    c6o, c6n = sel(co, "six"), sel(cn, "six")
    check(0.750, c6o.loc[42, "country_model"], "country model")
    add(sec, "Country-level macro model reaches 0.750 (country-year, seed 42)", "5.3 Granularity",
        f3(c6o.loc[42, "country_model"]), f3(c6n.loc[42, "country_model"]), rng(c6n.country_model),
        num_verdict([c6o.loc[42, "country_model"]], [c6n.loc[42, "country_model"]]),
        f"v2 {rel(OUT / 'fb07/fb07_open_checks.xlsx')} (3_country_model)",
        "Unchanged because the country model uses macro data only.")
    lvl_o = f3(c6o.loc[42, "country_model"]) == f3(c6o.loc[42, "bank_macro"])
    lvl_n = f3(c6n.loc[42, "country_model"]) == f3(c6n.loc[42, "bank_macro"])
    add(sec, "Country model level with the bank-level macro configuration in the reported seed", "5.3 Granularity",
        f"{f3(c6o.loc[42, 'country_model'])} vs {f3(c6o.loc[42, 'bank_macro'])}",
        f"{f3(c6n.loc[42, 'country_model'])} vs {f3(c6n.loc[42, 'bank_macro'])}",
        "below bank-level macro in " + f"{int((c6n.country_model < c6n.bank_macro).sum())}/5",
        "HOLDS" if lvl_n == lvl_o else "BREAKS", f"v2 {rel(OUT / 'fb07/fb07_open_checks.xlsx')} (3_country_model)",
        "In v2 the country model is below the bank-level macro configuration in every seed (with LR).")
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
        "" if okq else "LR now gives the bank-level block about half, outside 'a quarter to a third'.")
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
        "Interbank liabilities (x_ib_liab) enters the top three; log total assets drops to fourth." if kn < 5 else "")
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
        add(sec, f"Lag {lag}: at most {vo:.1%} of feature pairs have H^2 >= 0.10 ({', '.join(mo2)})", "5.3",
            f"{vo:.1%} ({', '.join(mo2)})", "", f"{vn:.1%} ({', '.join(mn2)})",
            "HOLDS" if f"{vo:.1%}" == f"{vn:.1%}" and mo2 == mn2 else "CHANGES", src + " (h_statistic)",
            "Interactions stay negligible; the maximum share and the models involved differ." if f"{vo:.1%}" != f"{vn:.1%}" else "")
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
        "HOLDS" if mx_n == mx_o else "CHANGES", src + " (regime_split, p < 0.05; 11a/11b on 2010-12, 11c/11d on 2011-12)",
        "'At most 8%' is still an upper bound but no longer the maximum; the maximum is now 3 of 48 (6%)." if mx_n < mx_o else "")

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
        "Micro's 2007 AUROC falls from 0.766-0.807 to about 0.70-0.72, further below the 0.851 hurdle.")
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
        "In seed 42 micro is still the only configuration above 0.5 within CEE; across seeds micro falls below 0.5 in two seeds." if not only_n else "")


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
        (", ".join(f"{k} {so[k]:.2f} -> {sn[k]:.2f}" for k in big.index) if not big.empty else "none"))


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
    loss_2010_12()
    df = pd.DataFrame(ROWS)
    same, readers = stale_files()
    counts = df.verdict.value_counts().to_dict()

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
          "CEE 0.507-0.681). Rule 1 = 2007 AUROC above 0.851 in all five seeds (point estimate); rule 2 (supporting) = "
          "AUROC within the 11 CEE countries, read here as 'above 0.5 in every seed', the reading behind the old claim. "
          "The v2 LOCO panel has fewer bank-years (1,836 against 1,901).",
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
          "- **fb15 v2 [FAIL] line.** `fb15_granularity_claims.txt` reports one FAIL ('integrated vs macro excludes zero "
          "in 5 of 20'): v2 gives 3 of 20. It is reported in section E.", ""]
    L += ["## Stale files in outputs/tables", "",
          f"Files in `{MAIN.as_posix()}/outputs/tables` that are byte-identical (SHA-256) to the same file in the old "
          "seed-42 repository's `outputs/tables`. They were not regenerated for v2 and must never be read as v2 values. "
          "'Used by' lists every script under `tools/paper_v2/` and `tools/` whose code (docstrings and comments "
          "excluded) names the file, and whether that line reads or writes it.", "",
          "| File | Used by |", "|---|---|"]
    for name in same:
        L.append(f"| {name} | {', '.join(readers[name]) if readers[name] else 'none'} |")
    L += ["", "Notes: `tools/paper_v2/fb21_v2.py` reads `indicator_check_micro.csv` only for an informational, "
          "non-asserting compare (its docstring says the file is stale). `tools/paper_v2/fb06_v2.py` falls back to "
          "`panel_index_<kind>.parquet` only when `data/engineered/parquet_saves/me_merged_<kind>.parquet` is missing; "
          "both v2 panels exist in the seed-42 tree, so the fallback is not used. `tools/eqw_score.py` names the stale "
          "panel index only in a comment and reads the v2 `me_merged_<kind>` panels (commit a31846f). The other "
          "`tools/*.py` hits are the original pipeline tools that produced these files (`indicator_check.py` and "
          "`bump_seed_check.py` write to the old repository; `granularity_all_configs.py` and "
          "`region_benchmark_testyears.py` read the stale panel index and write the stale xlsx). None of them is part "
          "of the v2 downstream run, and no v2 value in this report comes from any file in this list.", ""]
    report = "\n".join(L)
    assert "—" not in report, "no em dashes in the report"
    out("REPORT_v2_downstream.md").write_text(report, encoding="utf-8")
    print(f"written {out('REPORT_v2_downstream.md')}")
    print("verdicts:", counts)
    print("stale files:", len(same))


if __name__ == "__main__":
    main()
