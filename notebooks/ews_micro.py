"""Helpers for the micro and macro panel construction (notebooks 01 and 02)."""
import numpy as np
import pandas as pd


def panel_impute(df, id_col="bank_id", time_col="year"):
    """Impute a bank-year panel using past information only and return it in the caller's row order and index.

    1. within-bank forward fill (internal and trailing gaps)
    2. within-year cross-sectional median for what remains (e.g. leading gaps, banks with no data)

    No value is ever filled from a later year of the same bank (audit A8). The frame is sorted by
    (id, time) for the time-based operations, and the result is put back on the caller's index, so
    values can never land on another row when assigned back (audit A59).
    """
    if not df.index.is_unique:
        raise ValueError("panel_impute needs a unique index to restore the caller's row order")
    out = df.sort_values([id_col, time_col]).copy()
    cols = [c for c in out.columns if c not in [id_col, time_col]]

    out[cols] = out.groupby(id_col)[cols].ffill()
    out[cols] = out.groupby(time_col)[cols].transform(lambda x: x.fillna(x.median()))
    return out.reindex(df.index)


def forward_fill_levels(df, cols, id_col="country_iso3", time_col="year"):
    """Forward fill `cols` within each id, sorted by (id, time); returns a new frame with a reset index.

    Gaps take the previous year's value; leading NaNs stay NaN. Nothing is taken from a later year.
    """
    out = df.sort_values([id_col, time_col]).reset_index(drop=True)
    cols = [c for c in cols if c in out.columns]
    if cols:
        out[cols] = out.groupby(id_col)[cols].ffill()
    return out


def assert_observed_unchanged(before, after, cols, tol=1e-9):
    """Every cell observed in `before` must be unchanged in `after` (same index labels)."""
    for c in cols:
        obs = before[c].notna()
        diff = ~np.isclose(after.loc[obs.index[obs], c].astype(float),
                           before.loc[obs, c].astype(float), rtol=0, atol=tol)
        if diff.any():
            raise AssertionError(
                f"{c}: {int(diff.sum())} of {int(obs.sum())} observed cells changed by imputation")


# A20 (spec 4.3): a ratio cell that is imputed and missing because the data are missing is rebuilt from
# its level components, when both components are the bank's own values. Only pairs whose two levels are
# columns of the construction panel (NB01, short codes). r_cti is the ORBIS ratio in percent, hence the
# scale in RATIO_SCALE.
RATIO_COMPONENTS = {
    "c_leverage": ("x_assets", "x_equity"),
    "c_eqratio": ("x_equity", "x_assets"),
    "r_loans_assets": ("x_loans_gross", "x_assets"),
    "r_loans_dep": ("x_loans_gross", "x_dep"),
    "r_dep_liab": ("x_dep", "x_liab"),
    "r_cti": ("exp_total", "inc_op"),
}
RATIO_SCALE = {"r_cti": 100.0}


def own_value_mask(df, cols, id_col="bank_id", time_col="year"):
    """True where a cell is observed, or missing but preceded by an observation of the same bank.

    These are the cells `panel_impute` fills with the bank's own value (forward fill); the rest get
    the year median. Returned on the caller's index.
    """
    srt = df.sort_values([id_col, time_col])
    seen = srt[cols].notna().astype(int).groupby(srt[id_col]).cummax().astype(bool)
    return seen.reindex(df.index)


def rebuild_ratios(panel, raw_missing, bound_rejected, own_levels, bounds, ratios, observed_levels=None):
    """Rebuild imputed ratio cells from their (imputed) level components; returns (panel, report).

    A cell is rebuilt as num / den (times RATIO_SCALE) only if it was missing in the raw data, was not
    set to NaN by a domain bound, both components are the bank's own values (`own_levels`), and the
    rebuilt value is finite and passes `bounds[ratio]` (inclusive). Otherwise the 4.2 value in `panel`
    stays. All masks are boolean frames aligned to `panel`.

    `observed_levels` marks components observed in the raw row. A ratio missing although both of its
    components were observed was rejected at source (ORBIS suppressed it, or a zero denominator gave
    inf -> NaN); that is not missing data, so it is never rebuilt and is reported as `excluded_source`.
    """
    out = panel.copy()
    rows = []
    for r in ratios:
        num, den = RATIO_COMPONENTS[r]
        rejected = bound_rejected[r].reindex(out.index, fill_value=False).astype(bool)
        missing = raw_missing[r].reindex(out.index, fill_value=False).astype(bool) & ~rejected
        if observed_levels is None:
            source = pd.Series(False, index=out.index)
        else:
            source = missing & observed_levels[num].astype(bool) & observed_levels[den].astype(bool)
        candidate = missing & ~source
        own = own_levels[num].astype(bool) & own_levels[den].astype(bool)
        value = RATIO_SCALE.get(r, 1.0) * out[num].astype(float) / out[den].astype(float)
        lo, hi = bounds.get(r, (-np.inf, np.inf))
        valid = np.isfinite(value) & (value >= lo) & (value <= hi)
        rebuild = candidate & own & valid
        out.loc[rebuild, r] = value[rebuild]
        rows.append({
            "ratio": r, "rebuilt": int(rebuild.sum()), "kept_4_2": int((candidate & ~rebuild).sum()),
            "excluded_bound": int(rejected.sum()), "excluded_source": int(source.sum()),
            "kept_median_component": int((candidate & ~own).sum()),
            "kept_rebuilt_fails_bound": int((candidate & own & ~valid).sum()),
        })
    return out, pd.DataFrame(rows)
