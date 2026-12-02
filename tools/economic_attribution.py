"""Economic attribution (spec section 5): read-only tool over a run's saved outputs; it writes aggregates only.

It never refits a model and never changes the stored predictions or SHAP values. All results are
descriptive, not pre-registered.

  E1  indicator_directions: per indicator the rank and within-model share of mean |SHAP|, the sign of
      Spearman rho(value, SHAP) per model fit, the quintile shape (fb21 rule, tolerance 10%), the share of
      the indicator's variance that lies between countries (eta squared, test years), and a capital
      composite row (rho(equity ratio, SHAP_leverage + SHAP_equity ratio)). The reportable-direction rule
      of NB15 cell 61 (fb21) is reported next to it: |median rho| > 0.30, at least 5 of 6 models agree in
      sign, at least 80% of evaluable models monotone.
  E2  country_profiles: per crisis country and indicator the median over model fits of mean SHAP over the
      country's bank-years divided by the model's SHAP std; the three indicators pushing up most and down most.
  E3  false_alarms: non-crisis country-years whose mean bank-level predicted probability is at or above
      the model's loss-rule threshold (alarm when p >= tau); the threshold for test year t is minimised on
      the same model's stored predictions for t-1 (fb05 rule). Reports how many of the six models flag
      each, plus the E2 profile of country-years flagged by at least PROFILE_MIN_MODELS models.
  E4  West vs CEE and E5 euro vs non-euro: group_directions, E1 within each group plus crisis-country counts.

A model fit whose SHAP for an indicator is zero everywhere (std 0) never uses that indicator: it is left out
for that indicator (n_used), counted neither as a sign nor as monotone. Prototypes: Paper IJF/feedback-oct/
scripts/fb23_indicator_country_check.py (measures) and fb21_direction_2011.py (reportable rule).

Stored predictions are matched to banks through the test_ids.parquet that the modelling notebooks write next
to proba_store_final.pkl (attach_ids).

CLI:  py -3.12 tools/economic_attribution.py --run <repo root> [<repo root> ...] --out outputs/economic
"""
import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CEE = ["BGR", "CZE", "EST", "HRV", "HUN", "LTU", "LVA", "POL", "ROU", "SVN", "SVK"]
WEST = ["AUT", "BEL", "DEU", "DNK", "ESP", "FIN", "FRA", "GRC", "IRL", "ITA", "LUX", "NLD", "PRT", "SWE"]
# First year of euro membership. Founding members (1999): all West countries in the sample except DNK and
# SWE; GRC from 2001. CEE members by their own entry year.
EURO_FROM = {"EST": 2011, "SVK": 2009, "SVN": 2007, "LVA": 2014, "LTU": 2015,
             **{c: 1999 for c in WEST if c not in ("DNK", "SWE", "GRC")}, "GRC": 2001}

LABEL = {"r_cti": "Cost-to-income", "x_loans_gross": "Gross loans", "x_ib_liab": "Interbank liabilities",
         "inc_nii": "Net interest income", "p_nim": "Net interest margin", "inc_op": "Operating income",
         "p_roa": "ROA", "p_roe": "ROE", "x_dep": "Customer deposits", "c_eqratio": "Equity ratio",
         "l_assets": "Log total assets", "l_loans": "Log gross loans", "r_loans_assets": "Loans-to-assets",
         "r_dep_liab": "Deposits-to-liabilities", "c_leverage": "Leverage", "cr_impchg": "Impairment charges",
         "r_loans_dep": "Loans-to-deposits", "l_obsi": "Log off-balance-sheet items",
         "capital": "Capital (leverage + equity ratio)"}
CAPITAL = ("c_eqratio", "c_leverage")  # composite, read against the equity ratio
KEYS = ["bank_id", "year"]
MODELS = ["logistic_regression", "random_forest", "xgboost", "mlp", "decision_tree", "lightgbm"]
ALPHAS = (0.7, 0.8, 0.9)
PROFILE_MIN_MODELS = 3  # E3: profile a false alarm when at least half of the six models flag it
PANELS = {"11a": "me_merged_base", "11b": "me_merged_robust",
          "11c": "me_merged_base_lag2", "11d": "me_merged_robust_lag2"}


def attach_ids(proba, ids):
    """Attach identifiers to one proba_store value for one test year.

    proba : (y_true_list, y_proba_list) as stored in proba_store.
    ids   : the test_ids rows of that test year, sorted by `row`.
    Returns ids plus columns y_true and proba. Raises ValueError when the lengths differ or when
    ids.crisis differs from the stored y_true anywhere (the row order would then be wrong).
    """
    y_true, y_proba = proba
    ids = ids.reset_index(drop=True)
    if not (len(y_true) == len(y_proba) == len(ids)):
        raise ValueError(
            f"length mismatch: y_true={len(y_true)}, proba={len(y_proba)}, ids={len(ids)}")
    y_true = np.asarray(y_true)
    if not np.array_equal(ids["crisis"].to_numpy().astype(int), y_true.astype(int)):
        raise ValueError("ids.crisis differs from stored y_true: row order does not match")
    out = ids.copy()
    out["y_true"] = y_true
    out["proba"] = np.asarray(y_proba, dtype=float)
    return out


# ---------------------------------------------------------------------------
# Measures (fb23 / fb21)
# ---------------------------------------------------------------------------
def euro_member(country, year):
    """True when `country` is a euro member in data year `year`."""
    return country in EURO_FROM and year >= EURO_FROM[country]


def spearman(x, y):
    xr, yr = pd.Series(x).rank().to_numpy(), pd.Series(y).rank().to_numpy()
    return np.nan if xr.std() == 0 or yr.std() == 0 else float(np.corrcoef(xr, yr)[0, 1])


def _profile(v, s):
    """fb23: mean SHAP per quintile of the indicator (ties broken by order)."""
    d = pd.DataFrame({"v": np.asarray(v), "s": np.asarray(s)}).dropna()
    if len(d) < 5:
        return np.full(5, np.nan)
    return d.groupby(pd.qcut(d.v.rank(method="first"), 5, labels=False), observed=True).s.mean().to_numpy()


def _monotone(prof, tol=0.10):
    """fb23/fb21: no reversal among steps larger than tol x the profile's range."""
    steps = np.diff(prof)
    big = steps[np.abs(steps) > tol * (prof.max() - prof.min())]
    return len(set(np.sign(big))) <= 1


def _monotone_fb21(v, s, n_bins=5, tol=0.10):
    """fb21 / NB15 cell 61 version, used only for the reportable-direction flag."""
    d = pd.DataFrame({"v": np.asarray(v), "s": np.asarray(s)}).dropna()
    if len(d) < 50 or d.s.nunique() < 2:
        return np.nan
    try:
        prof = d.groupby(pd.qcut(d.v, n_bins, duplicates="drop"), observed=True).s.mean().to_numpy()
    except ValueError:
        return np.nan
    if len(prof) < 3 or prof.max() == prof.min():
        return np.nan
    return float(_monotone(prof, tol))


def between_share(rows, col, country="country_iso"):
    """Share of the variance of `col` that lies between countries (eta squared)."""
    d = rows[[country, col]].dropna()
    total = d[col].var()
    if not total > 0:
        return np.nan
    return float(d.groupby(country)[col].transform("mean").var() / total)


def _fit_keys(shap):
    return ["seed", "model_name"] if "seed" in shap.columns else ["model_name"]


def _shap_cols(shap):
    return [c for c in shap.columns if c.startswith("shap_") and shap[c].notna().any()]


def _merge(shap, panel, feats):
    if panel.duplicated(KEYS).any():
        raise ValueError("panel has duplicate (bank_id, year) rows")
    extra = [c for c in ("country_iso", "crisis") if c not in shap.columns]
    cols = [f for f in dict.fromkeys(feats) if f in panel.columns and f not in shap.columns]
    m = shap.merge(panel[KEYS + extra + cols], on=KEYS, how="left", validate="many_to_one")
    if m["country_iso"].isna().any():
        raise ValueError(f"{int(m['country_iso'].isna().sum())} SHAP rows have no panel row")
    return m


def _fit_row(g, value, s, country="country_iso"):
    """Per-fit measures for one indicator (or the composite): value column name, SHAP series s."""
    d = pd.DataFrame({"c": g[country].to_numpy(), "v": g[value].to_numpy(), "s": np.asarray(s)}).dropna()
    sd = d.s.std()
    used = bool(sd > 0)
    out = dict(used=used, rho=np.nan, rho_within=np.nan, mono=np.nan, **{f"q{i}": np.nan for i in range(1, 6)})
    if used:
        prof = _profile(d.v, d.s) / sd
        dv = d.v - d.groupby("c").v.transform("mean")
        ds = d.s - d.groupby("c").s.transform("mean")
        out.update(rho=spearman(d.v, d.s), rho_within=spearman(dv, ds), mono=float(_monotone(prof)),
                   **{f"q{i + 1}": p for i, p in enumerate(prof)})
    # fb21 / NB15 cell 61 inputs (own eligibility rules; a zero-SHAP fit gives NaN there as well)
    out["rho21"] = spearman(d.v, d.s) if len(d) >= 30 and d.v.nunique() >= 3 else np.nan
    out["mono21"] = _monotone_fb21(d.v, d.s)
    return out


def _reportable(fits):
    """NB15 cell 61 rule over the model fits of one seed: -1, 0 or +1."""
    rhos = fits["rho21"].to_numpy(float)
    monos = fits["mono21"].to_numpy(float)
    if np.all(np.isnan(rhos)):
        return 0
    med = np.nanmedian(rhos)
    agree = max((rhos > 0).sum(), (rhos < 0).sum())
    n_eval = np.sum(~np.isnan(monos))
    shaped = n_eval > 0 and np.nansum(monos) / n_eval >= 0.80
    return int(np.sign(med)) if (abs(med) > 0.30 and agree >= 5 and shaped) else 0


def indicator_directions(shap, panel, features):
    """E1. shap: rows of one configuration, variant and test window (optionally a `seed` column);
    panel: the run's own panel; features: indicators to report (without the shap_ prefix).
    Share = within-model share of mean |SHAP| over all SHAP columns present in `shap`.
    Adds a `capital` row when both c_eqratio and c_leverage are among `features`."""
    allcols = _shap_cols(shap)
    m = _merge(shap, panel, features)
    years = sorted(shap["year"].unique())
    prows = panel[panel["year"].isin(years) & panel["country_iso"].isin(m["country_iso"].unique())]
    keys = _fit_keys(m)
    capital = all(c in features for c in CAPITAL)
    fits = []
    for k, g in m.groupby(keys):
        k = k if isinstance(k, tuple) else (k,)
        ident = dict(zip(keys, k))
        imp = g[allcols].abs().mean()
        tot = imp.sum()
        for f in features:
            share = 100 * imp[f"shap_{f}"] / tot if tot > 0 else np.nan
            fits.append(dict(ident, feature=f, share=share, **_fit_row(g, f, g[f"shap_{f}"])))
        if capital:
            s = g["shap_c_eqratio"] + g["shap_c_leverage"]
            share = 100 * (imp["shap_c_eqratio"] + imp["shap_c_leverage"]) / tot if tot > 0 else np.nan
            fits.append(dict(ident, feature="capital", share=share, **_fit_row(g, "c_eqratio", s)))
    r = pd.DataFrame(fits)
    if "seed" not in r.columns:
        r["seed"] = 0
    single = r[r.feature != "capital"]
    seed_rank = (single.groupby(["seed", "feature"]).share.mean().groupby(level="seed")
                 .rank(ascending=False, method="min"))
    rows = []
    for f, g in r.groupby("feature", sort=False):
        rep = pd.Series([_reportable(gs) for _, gs in g.groupby("seed")])
        used = g[g.used]
        sr = seed_rank.xs(f, level="feature") if f != "capital" else pd.Series(dtype=float)
        rows.append(dict(
            feature=f, indicator=LABEL.get(f, f), share=g.share.mean(),
            rank_min=sr.min() if len(sr) else np.nan, rank_max=sr.max() if len(sr) else np.nan,
            n_fits=len(g), n_used=len(used), n_neg=int((used.rho < 0).sum()), n_pos=int((used.rho > 0).sum()),
            n_monotone=int(used.mono.sum()), rho_median=used.rho.median(), rho_within=used.rho_within.median(),
            between_share=between_share(prows, "c_eqratio" if f == "capital" else f),
            **{f"q{i}": used[f"q{i}"].median() for i in range(1, 6)},
            n_seeds=int(rep.size), reportable_neg=int((rep < 0).sum()), reportable_pos=int((rep > 0).sum())))
    out = pd.DataFrame(rows)
    out["direction"] = np.select(
        [out.reportable_pos == out.n_seeds, out.reportable_neg == out.n_seeds],
        ["higher -> higher risk", "higher -> lower risk"], "not reportable")
    is_cap = out.feature == "capital"
    out.insert(0, "rank", np.nan)
    out.loc[~is_cap, "rank"] = out.loc[~is_cap, "share"].rank(ascending=False, method="min")
    return pd.concat([out[~is_cap].sort_values("rank"), out[is_cap]], ignore_index=True)


def country_profiles(shap, panel, countries, rank_features=None):
    """E2. Per country in `countries` and indicator: the median over model fits of the mean SHAP over the
    country's bank-years divided by the model's SHAP std.
      z_model     : std of all of the model's SHAP values (all indicators, all bank-years in `shap`);
                    keeps indicators comparable within a model, so it drives top_up / top_down.
      z_indicator : std of that indicator's SHAP in the model (the fb23 profile scale), for reference.
    A fit with zero SHAP std for an indicator is left out for that indicator. top_up / top_down rank the
    three indicators with the largest positive / negative z_model among `rank_features` (default: all)."""
    allcols = _shap_cols(shap)
    feats = [c[5:] for c in allcols]
    rank_features = feats if rank_features is None else list(rank_features)
    m = _merge(shap, panel, [])
    keys = _fit_keys(m)
    recs = []
    for _, g in m.groupby(keys):
        pooled = np.nanstd(g[allcols].to_numpy(float), ddof=1)
        sds = g[allcols].std()
        sel = g[g.country_iso.isin(countries)]
        means = sel.groupby("country_iso")[allcols].mean()
        nby = sel.groupby("country_iso").size()
        for c in means.index:
            for col in allcols:
                if not sds[col] > 0:
                    continue
                recs.append(dict(country_iso=c, feature=col[5:], n_bankyears=int(nby[c]),
                                 z_model=means.loc[c, col] / pooled, z_indicator=means.loc[c, col] / sds[col]))
    r = pd.DataFrame(recs)
    out = (r.groupby(["country_iso", "feature"])
             .agg(n_bankyears=("n_bankyears", "max"), n_used=("z_model", "size"),
                  z_model=("z_model", "median"), z_indicator=("z_indicator", "median"))
             .reset_index())
    out.insert(2, "indicator", out.feature.map(lambda f: LABEL.get(f, f)))
    out["top_up"] = np.nan
    out["top_down"] = np.nan
    for _, g in out[out.feature.isin(rank_features)].groupby("country_iso"):
        up = g[g.z_model > 0].z_model.rank(ascending=False, method="first")
        dn = g[g.z_model < 0].z_model.rank(ascending=True, method="first")
        out.loc[up[up <= 3].index, "top_up"] = up[up <= 3]
        out.loc[dn[dn <= 3].index, "top_down"] = dn[dn <= 3]
    return out.sort_values(["country_iso", "z_model"], ascending=[True, False]).reset_index(drop=True)


def group_directions(shap, panel, groups, features):
    """E4/E5: indicator_directions within each group of countries, plus crisis-country counts."""
    years = sorted(shap["year"].unique())
    m = _merge(shap[KEYS], panel, [])
    outs = []
    for name, countries in groups.items():
        pg = panel[panel.country_iso.isin(countries)]
        mask = m.country_iso.isin(countries).to_numpy()
        if not mask.any():
            continue
        res = indicator_directions(shap[mask], pg, features)
        win = pg[pg.year.isin(years)]
        cc = sorted(win.loc[win.crisis == 1, "country_iso"].unique())
        res.insert(0, "group", name)
        res.insert(1, "n_countries", win.country_iso.nunique())
        res.insert(2, "n_crisis_countries", len(cc))
        res.insert(3, "n_crisis_country_years",
                   int(win.loc[win.crisis == 1, ["country_iso", "year"]].drop_duplicates().shape[0]))
        res.insert(4, "crisis_countries", " ".join(cc))
        res.insert(5, "n_shap_rows", int(mask.sum()))
        outs.append(res)
    return pd.concat(outs, ignore_index=True)


# ---------------------------------------------------------------------------
# E3 false alarms (loss rule copied from Paper IJF/feedback-oct/scripts/fb05_loss_rule_full.py)
# ---------------------------------------------------------------------------
def _rates(y, p, tau):
    y = np.asarray(y)
    a = np.asarray(p) >= tau
    mr = ((~a) & (y == 1)).sum() / max((y == 1).sum(), 1)
    far = (a & (y == 0)).sum() / max((y == 0).sum(), 1)
    return mr, far


def loss_threshold(y, p, alpha):
    """Threshold minimising alpha*MR + (1-alpha)*FAR on (y, p); candidates are the observed scores
    (alarm when p >= tau) plus one above the maximum (never alarm). Ties: the highest threshold."""
    p = np.asarray(p, dtype=float)
    cands = np.unique(np.r_[p, np.max(p) + 1e-9])
    best, best_tau = np.inf, None
    for tau in cands:
        mr, far = _rates(y, p, tau)
        L = alpha * mr + (1 - alpha) * far
        if L <= best + 1e-12:
            best, best_tau = L, tau
    return float(best_tau)


def e3_thresholds(proba_store, alphas=ALPHAS, variant="baseline_t1", models=MODELS):
    """Loss-rule threshold per alpha, configuration, model and test year t, minimised on the stored
    predictions for t-1. A test year without a stored predecessor gets no row."""
    rows = []
    for (mod, config, t, var), (y, p) in proba_store.items():
        if var != variant or mod not in models or (mod, config, int(t) + 1, var) not in proba_store:
            continue
        for a in alphas:
            rows.append(dict(alpha=a, config=config, model_name=mod, year=int(t) + 1, ref_year=int(t),
                             tau=loss_threshold(np.asarray(y), p, a)))
    return pd.DataFrame(rows, columns=["alpha", "config", "model_name", "year", "ref_year", "tau"])


def false_alarm_profiles(counts, shap, panel, min_models=PROFILE_MIN_MODELS, rank_features=None):
    """E2 profile (country_profiles) of each country-year in `counts` flagged by >= min_models models.
    shap: rows of one configuration and variant. Each country-year is its own unit (its bank-years in
    that year); z_model keeps the model's pooled SHAP std over all rows of `shap`, as in E2."""
    flagged = counts[counts.n_models_flagging >= min_models][["country", "year"]].drop_duplicates()
    if shap is None or flagged.empty:
        return pd.DataFrame()
    m = _merge(shap, panel, [])
    m["country_iso"] = m["country_iso"].astype(str) + ":" + m["year"].astype(int).astype(str)
    present = set(m["country_iso"])
    units = [u for u in (f"{c}:{int(y)}" for c, y in flagged.itertuples(index=False)) if u in present]
    if not units:
        return pd.DataFrame()
    unit_panel = m[KEYS + ["country_iso"]].drop_duplicates(KEYS)
    prof = country_profiles(m, unit_panel, units,
                            rank_features=rank_features)
    unit = prof.pop("country_iso").str.split(":", expand=True)
    prof.insert(0, "country", unit[0])
    prof.insert(1, "year", unit[1].astype(int))
    return prof


def false_alarms(proba_store, ids, shap, panel, alphas=ALPHAS, spec="", variant="baseline_t1",
                 models=MODELS, min_models=PROFILE_MIN_MODELS, rank_features=None):
    """E3. Per alpha, configuration and non-crisis country-year in a test year that has a stored
    predecessor: n_models_flagging = number of `models` whose mean bank-level predicted probability for
    the country-year is >= that model's loss-rule threshold (e3_thresholds). ids: test_ids.parquet rows.
    Optional shap (rows of `variant`, column feature_set) and panel add top_up / top_down (E2 profile) for
    country-years flagged by >= min_models models; rank_features: dict config -> indicators to rank."""
    th = e3_thresholds(proba_store, alphas, variant, models)
    tau = th.set_index(["alpha", "config", "model_name", "year"]).tau
    rows = []
    for (config, t), _ in th.groupby(["config", "year"]):
        idt = ids[ids.test_year == t].sort_values("row")
        means = {}
        for mod in models:
            key = (mod, config, t, variant)
            if key in proba_store:
                a = attach_ids(proba_store[key], idt)
                means[mod] = a.groupby("country_iso").agg(crisis=("y_true", "max"), n_banks=("proba", "size"),
                                                          mean_proba=("proba", "mean"))
        base = next(iter(means.values()))
        for c in base.index[base.crisis == 0]:
            mp = {mod: g.loc[c, "mean_proba"] for mod, g in means.items()}
            for al in alphas:
                taus = {mod: tau[(al, config, mod, t)] for mod in means}
                flags = [mod for mod in means if mp[mod] >= taus[mod]]
                rows.append(dict(alpha=al, spec=spec, config=config, country=c, year=int(t),
                                 n_models_flagging=len(flags), n_models=len(means),
                                 models_flagging=" ".join(flags), n_banks=int(base.loc[c, "n_banks"]),
                                 mean_proba_median=float(np.median(list(mp.values()))),
                                 tau_median=float(np.median(list(taus.values())))))
    cols = ["alpha", "spec", "config", "country", "year", "n_models_flagging", "n_models", "models_flagging",
            "n_banks", "mean_proba_median", "tau_median"]
    out = pd.DataFrame(rows, columns=cols)
    out["top_up"] = ""
    out["top_down"] = ""
    if shap is not None and len(out):
        for config, g in out.groupby("config"):
            s = shap[shap.feature_set == config]
            if s.empty:
                continue
            s = s[[c for c in s.columns if not c.startswith("shap_")] + _shap_cols(s)]
            prof = false_alarm_profiles(g, s, panel, min_models, (rank_features or {}).get(config))
            for (c, y), pg in (prof.groupby(["country", "year"]) if len(prof) else []):
                sel = ((out.config == config) & (out.country == c) & (out.year == y)
                       & (out.n_models_flagging >= min_models))
                out.loc[sel, "top_up"] = " ".join(pg[pg.top_up.notna()].sort_values("top_up").feature)
                out.loc[sel, "top_down"] = " ".join(pg[pg.top_down.notna()].sort_values("top_down").feature)
    return out.sort_values(["alpha", "config", "year", "n_models_flagging", "country"],
                           ascending=[True, True, True, False, True]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def run_label(run):
    """Seed label of a run folder; resolved so that `--run .` gives the folder name."""
    return Path(run).resolve().name


def _load(runs, spec, variant, years):
    shaps, panel, paths = [], None, []
    for run in runs:
        sp = run / f"outputs/attribution/outputs_{spec}/shap_values_{spec}.parquet"
        pp = run / f"data/engineered/parquet_saves/{PANELS[spec]}.parquet"
        if not (sp.exists() and pp.exists()):
            return None, None, [f"{spec}: skipped, missing {sp if not sp.exists() else pp}"]
        sv = pd.read_parquet(sp)
        sv = sv[(sv.variant == variant) & sv.test_year.isin(years)].copy()
        sv["seed"] = run_label(run)
        shaps.append(sv)
        p = pd.read_parquet(pp)
        if panel is None:
            panel = p
        elif not p.sort_values(KEYS).reset_index(drop=True).equals(panel.sort_values(KEYS).reset_index(drop=True)):
            raise ValueError(f"{spec}: panel of {run} differs from the panel of {runs[0]}; runs cannot be pooled")
        paths += [str(sp), str(pp)]
    return pd.concat(shaps, ignore_index=True), panel, paths


def main(argv=None):
    ap = argparse.ArgumentParser(description="Economic attribution E1, E2, E4, E5 (descriptive).")
    ap.add_argument("--run", nargs="+", required=True, type=Path, help="repo root(s) of a run (one per seed)")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--specs", nargs="+", default=["11a", "11c", "11b", "11d"])
    ap.add_argument("--variant", default="baseline_t1")
    ap.add_argument("--years", nargs="+", type=int, default=[2011, 2012])
    ap.add_argument("--alphas", nargs="+", type=float, default=list(ALPHAS))
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    inputs, notes, written = [], [], []
    e3_written = []
    for spec in a.specs:
        shap, panel, info = _load(a.run, spec, a.variant, a.years)
        e3_counts, e3_profiles, e3_taus = [], [], []
        for run in a.run:
            res = run / f"outputs/results/{spec}"
            ids_path, ps_path = res / "test_ids.parquet", res / "proba_store_final.pkl"
            if not (ids_path.exists() and ps_path.exists()):
                notes.append(f"{spec} {run_label(run)}: E3 skipped, no {ids_path if not ids_path.exists() else ps_path} "
                             "(a run from before the identifiers were saved cannot be matched to countries)")
                continue
            with open(ps_path, "rb") as fh:
                store = pickle.load(fh)
            store = {k: v for k, v in store.items() if int(k[2]) in a.years or int(k[2]) + 1 in a.years}
            ids = pd.read_parquet(ids_path)
            run_shap = None if shap is None else shap[shap.seed == run_label(run)]
            rf = None
            if run_shap is not None:
                macro_f = [c[5:] for c in _shap_cols(run_shap[run_shap.feature_set == "macro"])]
                rf = {cfg: [c[5:] for c in _shap_cols(run_shap[run_shap.feature_set == cfg])
                            if c[5:] not in macro_f] for cfg in ("micro", "integrated")}
            cnt = false_alarms(store, ids, run_shap, panel, alphas=a.alphas, spec=spec, variant=a.variant,
                               rank_features=rf)
            cnt = cnt[cnt.year.isin(a.years)]
            cnt.insert(0, "seed", run_label(run))
            e3_counts.append(cnt)
            th = e3_thresholds(store, a.alphas, a.variant)
            th = th[th.year.isin(a.years)]
            th.insert(0, "seed", run_label(run))
            th.insert(1, "spec", spec)
            e3_taus.append(th)
            if run_shap is not None:
                for cfg, g in cnt.groupby("config"):
                    s = run_shap[run_shap.feature_set == cfg]
                    if s.empty:
                        continue
                    s = s[[c for c in s.columns if not c.startswith("shap_")] + _shap_cols(s)]
                    for al, ga in g.groupby("alpha"):
                        pr = false_alarm_profiles(ga, s, panel, rank_features=(rf or {}).get(cfg))
                        if len(pr):
                            for i, (col, v) in enumerate([("seed", run_label(run)), ("alpha", al),
                                                          ("spec", spec), ("config", cfg)]):
                                pr.insert(i, col, v)
                            e3_profiles.append(pr)
        if e3_counts:
            yrs = sorted(int(y) for y in pd.concat(e3_counts).year.unique())
            missing = [y for y in a.years if y not in yrs]
            if missing:
                notes.append(f"{spec}: E3 covers test years {yrs} only; {missing} have no stored predecessor "
                             "year for the threshold (lag 2: the first test year, 2011, has none)")
            for name, parts in [("e3_false_alarm_counts", e3_counts), ("e3_false_alarm_profiles", e3_profiles),
                                ("e3_thresholds", e3_taus)]:
                if parts:
                    f = a.out / f"{name}_{spec}.csv"
                    pd.concat(parts, ignore_index=True).to_csv(f, index=False)
                    written.append(f.name)
                    e3_written.append(f.name)
        if shap is None:
            notes += info
            continue
        inputs += info
        unknown = set(panel.country_iso) - set(CEE) - set(WEST)
        if unknown:
            raise ValueError(f"{spec}: countries outside CEE/West: {sorted(unknown)}")
        macro = [c[5:] for c in _shap_cols(shap[shap.feature_set == "macro"])]
        win = panel[panel.year.isin(a.years)]
        crisis_countries = sorted(win.loc[win.crisis == 1, "country_iso"].unique())
        # E5 assigns each country to one group for the whole window, so the window must not cross a
        # euro entry year (e.g. EST 2011: a 2010-2011 window would put EST in both groups). Stop loudly.
        euro = {c: {euro_member(c, y) for y in a.years} for c in sorted(panel.country_iso.unique())}
        if any(len(v) > 1 for v in euro.values()):
            raise ValueError(f"euro membership changes within the window {a.years}: {euro}")
        euro_groups = {"euro": [c for c, v in euro.items() if True in v],
                       "non-euro": [c for c, v in euro.items() if False in v]}
        e1, e2, e4, e5 = [], [], [], []
        for config in ["micro", "integrated"]:
            s = shap[shap.feature_set == config]
            s = s[[c for c in s.columns if not c.startswith("shap_")] + _shap_cols(s)]
            feats = [c[5:] for c in _shap_cols(s)]
            bank = [f for f in feats if f not in macro]
            if not all(c in feats for c in CAPITAL):
                notes.append(f"{spec} {config}: capital composite skipped "
                             "(c_leverage and c_eqratio not both present)")

            def tag(df, config=config):
                kind = df.feature.map(lambda f: "composite" if f == "capital" else
                                      ("macro" if f in macro else "bank"))
                df.insert(0, "spec", spec)
                df.insert(1, "config", config)
                df.insert(2, "kind", kind)
                return df

            d1 = indicator_directions(s, panel, feats)
            d1.insert(1, "rank_bank", d1["rank"].where(~d1.feature.isin(macro + ["capital"]))
                      .rank(method="min"))
            e1.append(tag(d1))
            e2.append(tag(country_profiles(s, panel, crisis_countries, rank_features=bank)))
            e4.append(tag(group_directions(s, panel, {"CEE": CEE, "West": WEST}, feats)))
            e5.append(tag(group_directions(s, panel, euro_groups, feats)))
        for name, parts in [("e1_directions", e1), ("e2_country_profiles", e2),
                            ("e4_west_cee", e4), ("e5_euro", e5)]:
            f = a.out / f"{name}_{spec}.csv"
            pd.concat(parts, ignore_index=True).to_csv(f, index=False)
            written.append(f.name)
        ov = pd.DataFrame({"country_iso": sorted(panel.country_iso.unique())})
        ov["region"] = np.where(ov.country_iso.isin(CEE), "CEE", "West")
        ov["euro"] = ov.country_iso.map(lambda c: "euro" if True in euro[c] else "non-euro")
        cy = win[win.crisis == 1].drop_duplicates(["country_iso", "year"]).groupby("country_iso").size()
        ov["crisis_years_in_window"] = ov.country_iso.map(cy).fillna(0).astype(int)
        ov["crisis_country"] = ov.country_iso.isin(crisis_countries)
        f = a.out / f"e5_overlap_{spec}.csv"
        ov.to_csv(f, index=False)
        written.append(f.name)
        cross = ov[ov.crisis_country].groupby(["region", "euro"]).country_iso.apply(" ".join)
        notes.append(f"{spec}: crisis countries by region x euro: "
                     + "; ".join(f"{k[0]}/{k[1]}: {v}" for k, v in cross.items()))
    readme = [
        "Economic attribution (spec section 5): E1, E2, E3, E4, E5.",
        "DESCRIPTIVE, NOT PRE-REGISTERED. These tables do not change the models or the main results.",
        "",
        f"Variant: {a.variant}. Test years: {a.years}. Configurations: micro, integrated.",
        f"Runs (seed column = folder name): {', '.join(str(r) for r in a.run)}",
        "Inputs (each run's own SHAP values and its own panels):", *[f"  {p}" for p in inputs], "",
        "Files (one per analysis and spec; columns spec/config/kind identify the rows):",
        *[f"  {w}" for w in written], "",
        "Definitions:",
        "  share: within-model share of mean |SHAP| over all features of the configuration, mean over fits;",
        "    rank over all features (macro included in integrated), rank_bank over bank-level indicators only;",
        "    rank_min / rank_max over seeds.",
        "  n_neg / n_pos: fits with Spearman rho(value, SHAP) < 0 / > 0. n_used excludes fits whose SHAP std",
        "    is 0 for the indicator (the model never uses it); those count neither as a sign nor as monotone.",
        "  n_monotone: quintile profile (fb23) without reversal, tolerance 10% of the profile's range.",
        "  q1..q5: quintile profile, mean SHAP / that fit's SHAP std for the indicator, median over used fits.",
        "  between_share: variance of country means / total variance of the indicator, panel rows in the test years.",
        "  rho_within: Spearman rho after subtracting the country mean from value and SHAP (median over fits).",
        "  reportable_neg / reportable_pos: seeds in which the NB15 cell 61 rule holds (|median rho| > 0.30,",
        "    >= 5 of 6 models agree in sign, >= 80% of evaluable models monotone; fb21 implementation).",
        "    direction: the rule's direction when it holds in every seed, else 'not reportable'.",
        "  capital: rho(equity ratio, SHAP_leverage + SHAP_equity ratio); separate signs are not findings.",
        "  kind: bank = bank-level indicator, macro = macro indicator (integrated only, listed for reference),",
        "    composite = capital row.",
        "  E2 z_model: mean SHAP over the country's bank-years / std of all the model's SHAP values (all features,",
        "    all bank-years), median over fits; top_up / top_down rank bank-level indicators only.",
        "    z_indicator: the same mean divided by the indicator's own SHAP std (fb23 scale), for reference.",
        "  E2 crisis countries: crisis == 1 in any test year.",
        "  E4: CEE = " + " ".join(CEE) + "; West = " + " ".join(WEST) + ".",
        "  E5: euro membership in the data year (EURO_FROM in the code); constant within the window.",
        f"  E3 (alpha {', '.join(str(x) for x in a.alphas)}): a non-crisis country-year is flagged by a model when",
        "    the mean of its banks' predicted probabilities is >= that model's loss-rule threshold (alarm when",
        "    p >= tau, minimising alpha*MR + (1-alpha)*FAR, ties to the highest threshold; fb05 rule). The",
        "    threshold for test year t is minimised on the same model, configuration and variant's stored",
        "    predictions for year t-1. Lag 1 (11a/11b): 2011 uses 2010, 2012 uses 2011. Lag 2 (11c/11d): E3",
        "    covers 2012 only, because the first test year 2011 has no stored predecessor.",
        "    e3_false_alarm_counts: every non-crisis country-year with n_models_flagging (of the six models;",
        "    lr_no_dummies excluded), also when 0. mean_proba_median / tau_median: median over the models.",
        f"    e3_false_alarm_profiles / top_up, top_down: E2 profile of country-years flagged by >= "
        f"{PROFILE_MIN_MODELS} of 6 models",
        "    (the country-year's own bank-years; z_model = model's pooled SHAP std over the window; macro",
        "    configuration ranks all its indicators, micro/integrated rank bank-level indicators only).",
        "    e3_thresholds: tau per alpha, configuration, model and test year (ref_year = year it was fitted on).",
        "    E3 needs test_ids.parquet next to proba_store_final.pkl; runs without it are skipped (see Notes).",
        "", "Notes:", *[f"  {n}" for n in notes],
    ]
    (a.out / "README.txt").write_text("\n".join(readme) + "\n", encoding="utf-8")
    print("\n".join(readme))
    return 0


if __name__ == "__main__":
    sys.exit(main())
