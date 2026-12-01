import numpy as np
import pandas as pd
import pytest

from ews_micro import assert_observed_unchanged, panel_impute


def _toy():
    return pd.DataFrame({
        "bank_id": [1, 2, 1, 2, 1, 2],
        "year": [2010, 2010, 2011, 2011, 2012, 2012],
        "v": [10.0, 20.0, 11.0, np.nan, 12.0, 22.0],
    })


def test_panel_impute_keeps_observed_values():
    df = _toy()
    out = panel_impute(df)
    assert out.index.equals(df.index)
    obs = df["v"].notna()
    assert (out.loc[obs, "v"] == df.loc[obs, "v"]).all()
    assert out.loc[3, "v"] == pytest.approx(21.0)
    assert out["v"].notna().all()


def test_assert_observed_unchanged_raises():
    before = _toy()
    after = before.copy()
    after.loc[[0, 4], "v"] = [12.0, 10.0]
    with pytest.raises(AssertionError, match="v"):
        assert_observed_unchanged(before, after, ["v"])
    assert_observed_unchanged(before, before.fillna(0.0), ["v"])
