"""Helpers for the micro and macro panel construction (notebooks 01 and 02)."""
import numpy as np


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
