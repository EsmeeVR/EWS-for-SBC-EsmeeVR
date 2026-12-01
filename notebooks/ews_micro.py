"""Helpers for the micro panel construction (notebook 01)."""
import numpy as np
import pandas as pd


def panel_impute(df, id_col="bank_id", time_col="year"):
    """Impute a bank-year panel in three stages and return it in the caller's row order and index.

    1. within-bank linear interpolation, only inside gaps (edge NaNs stay)
    2. within-bank mean for what remains
    3. within-year median for banks with no data at all for a variable

    The frame is sorted by (id, time) for the time-based operations, and the result is put back on
    the caller's index, so values can never land on another row when assigned back (audit A59).
    """
    if not df.index.is_unique:
        raise ValueError("panel_impute needs a unique index to restore the caller's row order")
    out = df.sort_values([id_col, time_col]).copy()
    cols = [c for c in out.columns if c not in [id_col, time_col]]

    out[cols] = (
        out.groupby(id_col)[cols]
           .transform(lambda g: g.interpolate(method="linear", limit_area="inside"))
    )
    out[cols] = out.groupby(id_col)[cols].transform(lambda x: x.fillna(x.mean()))
    out[cols] = out.groupby(time_col)[cols].transform(lambda x: x.fillna(x.median()))
    return out.reindex(df.index)


def assert_observed_unchanged(before, after, cols, tol=1e-9):
    """Every cell observed in `before` must be unchanged in `after` (same index labels)."""
    for c in cols:
        obs = before[c].notna()
        diff = ~np.isclose(after.loc[obs.index[obs], c].astype(float),
                           before.loc[obs, c].astype(float), rtol=0, atol=tol)
        if diff.any():
            raise AssertionError(
                f"{c}: {int(diff.sum())} of {int(obs.sum())} observed cells changed by imputation")
