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


# ---- A20 (spec 4.3): imputed ratios rebuilt from the bank's own levels ----------------------------

from ews_micro import RATIO_COMPONENTS, own_value_mask, rebuild_ratios  # noqa: E402

LEV_BOUNDS = {"c_leverage": (0.0, 100.0)}


def _lev_case(assets, equity, lev_imputed, raw_missing, bound_rejected, own_assets=True, own_equity=True):
    """One bank-year row: components (already imputed), the 4.2 leverage value and the masks."""
    panel = pd.DataFrame({"x_assets": [assets], "x_equity": [equity], "c_leverage": [lev_imputed]})
    raw = pd.DataFrame({"c_leverage": [raw_missing]})
    bound = pd.DataFrame({"c_leverage": [bound_rejected]})
    own = pd.DataFrame({"x_assets": [own_assets], "x_equity": [own_equity]})
    return panel, raw, bound, own


def test_ratio_components_leverage():
    assert RATIO_COMPONENTS["c_leverage"] == ("x_assets", "x_equity")
    assert RATIO_COMPONENTS["r_dep_liab"] == ("x_dep", "x_liab")
    assert RATIO_COMPONENTS["r_loans_assets"] == ("x_loans_gross", "x_assets")


def test_rebuild_only_data_missing_cells():
    panel, raw, bound, own = _lev_case(1000.0, 50.0, 13.0, True, False)
    out, report = rebuild_ratios(panel, raw, bound, own, LEV_BOUNDS, ["c_leverage"])
    assert out.loc[0, "c_leverage"] == pytest.approx(20.0)
    row = report.set_index("ratio").loc["c_leverage"]
    assert (row["rebuilt"], row["kept_4_2"], row["excluded_bound"]) == (1, 0, 0)


def test_bound_rejected_never_rebuilt():
    # leverage 1000/5 = 200 was set to NaN by the bound; components observed, rebuild would also be valid
    # if the bound were not checked, so the mask alone must stop it
    panel, raw, bound, own = _lev_case(1000.0, 50.0, 13.0, False, True)
    out, report = rebuild_ratios(panel, raw, bound, own, LEV_BOUNDS, ["c_leverage"])
    assert out.loc[0, "c_leverage"] == pytest.approx(13.0)
    row = report.set_index("ratio").loc["c_leverage"]
    assert (row["rebuilt"], row["kept_4_2"], row["excluded_bound"]) == (0, 0, 1)


def test_median_component_not_used():
    panel, raw, bound, own = _lev_case(1000.0, 50.0, 13.0, True, False, own_equity=False)
    out, report = rebuild_ratios(panel, raw, bound, own, LEV_BOUNDS, ["c_leverage"])
    assert out.loc[0, "c_leverage"] == pytest.approx(13.0)
    row = report.set_index("ratio").loc["c_leverage"]
    assert (row["rebuilt"], row["kept_4_2"]) == (0, 1)


def test_rebuilt_value_must_pass_bound():
    panel, raw, bound, own = _lev_case(1500.0, 10.0, 13.0, True, False)  # 150 > 100
    out, report = rebuild_ratios(panel, raw, bound, own, LEV_BOUNDS, ["c_leverage"])
    assert out.loc[0, "c_leverage"] == pytest.approx(13.0)
    assert report.set_index("ratio").loc["c_leverage", "kept_4_2"] == 1


def test_observed_ratio_untouched():
    # observed leverage 12 although the components would give 20: never changed
    panel, raw, bound, own = _lev_case(1000.0, 50.0, 12.0, False, False)
    out, report = rebuild_ratios(panel, raw, bound, own, LEV_BOUNDS, ["c_leverage"])
    assert out.loc[0, "c_leverage"] == pytest.approx(12.0)
    row = report.set_index("ratio").loc["c_leverage"]
    assert (row["rebuilt"], row["kept_4_2"], row["excluded_bound"]) == (0, 0, 0)


def test_rebuild_keeps_caller_index_and_other_columns():
    panel = pd.DataFrame({"x_assets": [1000.0, 800.0], "x_equity": [50.0, 40.0], "c_leverage": [13.0, 9.0]},
                         index=[7, 3])
    raw = pd.DataFrame({"c_leverage": [False, True]}, index=[7, 3])
    bound = pd.DataFrame({"c_leverage": [False, False]}, index=[7, 3])
    own = pd.DataFrame({"x_assets": [True, True], "x_equity": [True, True]}, index=[7, 3])
    out, _ = rebuild_ratios(panel, raw, bound, own, LEV_BOUNDS, ["c_leverage"])
    assert out.index.equals(panel.index)
    assert out.loc[7, "c_leverage"] == pytest.approx(13.0)
    assert out.loc[3, "c_leverage"] == pytest.approx(20.0)
    assert out[["x_assets", "x_equity"]].equals(panel[["x_assets", "x_equity"]])


def test_own_value_mask():
    df = pd.DataFrame({
        "bank_id": ["A", "A", "A", "B", "B"],
        "year": [2006, 2005, 2007, 2005, 2006],
        "v": [np.nan, 1.0, np.nan, np.nan, 2.0],
    }, index=[10, 11, 12, 13, 14])
    own = own_value_mask(df, ["v"])
    assert own.index.equals(df.index)
    # A: observed 2005, forward-filled 2006 and 2007; B: leading gap 2005 (median), observed 2006
    assert own["v"].to_dict() == {10: True, 11: True, 12: True, 13: False, 14: True}


def test_source_rejected_never_rebuilt():
    # both components observed in the raw row, ratio missing anyway: rejected at source, keeps 4.2
    panel, raw, bound, own = _lev_case(1000.0, 50.0, 13.0, True, False)
    observed = pd.DataFrame({"x_assets": [True], "x_equity": [True]})
    out, report = rebuild_ratios(panel, raw, bound, own, LEV_BOUNDS, ["c_leverage"], observed_levels=observed)
    assert out.loc[0, "c_leverage"] == pytest.approx(13.0)
    row = report.set_index("ratio").loc["c_leverage"]
    assert (row["rebuilt"], row["kept_4_2"], row["excluded_bound"], row["excluded_source"]) == (0, 0, 0, 1)


def test_one_component_forward_filled_is_rebuilt():
    panel, raw, bound, own = _lev_case(1000.0, 50.0, 13.0, True, False)
    observed = pd.DataFrame({"x_assets": [True], "x_equity": [False]})  # equity forward-filled
    out, report = rebuild_ratios(panel, raw, bound, own, LEV_BOUNDS, ["c_leverage"], observed_levels=observed)
    assert out.loc[0, "c_leverage"] == pytest.approx(20.0)
    assert report.set_index("ratio").loc["c_leverage", "excluded_source"] == 0
