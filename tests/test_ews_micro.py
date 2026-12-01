import numpy as np
import pandas as pd
import pytest

from ews_micro import assert_observed_unchanged, forward_fill_levels, panel_impute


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
    assert out.loc[3, "v"] == pytest.approx(20.0)  # forward fill, not interpolation (4.2)
    assert out["v"].notna().all()


def test_alignment_with_shuffled_index():
    df = pd.DataFrame({
        "bank_id": [2, 1, 2, 1, 1, 2],
        "year": [2011, 2012, 2010, 2010, 2011, 2012],
        "v": [np.nan, 12.0, 20.0, 10.0, 11.0, 22.0],
    }, index=[5, 3, 9, 1, 7, 2])
    out = panel_impute(df)
    assert out.index.equals(df.index)
    assert out.loc[5, "v"] == pytest.approx(20.0)
    assert out.loc[3, "v"] == pytest.approx(12.0)
    assert out.loc[1, "v"] == pytest.approx(10.0)


def test_no_future_information():
    df = pd.DataFrame({
        "bank_id": ["A"] * 4,
        "year": [2005, 2006, 2007, 2008],
        "v": [1.0, np.nan, 3.0, np.nan],
    })
    out = panel_impute(df)
    assert out["v"].tolist() == [1.0, 1.0, 3.0, 3.0]


def test_leading_gap_uses_year_median():
    df = pd.DataFrame({
        "bank_id": ["B", "C", "D", "E", "B"],
        "year": [2005, 2005, 2005, 2005, 2006],
        "v": [np.nan, 2.0, 4.0, 6.0, 9.0],
    })
    out = panel_impute(df)
    assert out.loc[0, "v"] == pytest.approx(4.0)
    assert out.loc[4, "v"] == pytest.approx(9.0)


def test_forward_fill_levels_macro():
    df = pd.DataFrame({
        "country_iso3": ["AUT", "AUT", "AUT", "BEL", "BEL", "BEL"],
        "year": [2012, 2010, 2011, 2010, 2011, 2012],
        "x": [3.0, 1.0, np.nan, 5.0, 6.0, 7.0],
    })
    out = forward_fill_levels(df, ["x"])
    aut = out[out["country_iso3"] == "AUT"].sort_values("year")
    assert aut["x"].tolist() == [1.0, 1.0, 3.0]
    assert out["x"].notna().all()


def test_assert_observed_unchanged_raises():
    before = _toy()
    after = before.copy()
    after.loc[[0, 4], "v"] = [12.0, 10.0]
    with pytest.raises(AssertionError, match="v"):
        assert_observed_unchanged(before, after, ["v"])
    assert_observed_unchanged(before, before.fillna(0.0), ["v"])
