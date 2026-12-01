import pandas as pd
import pytest

from economic_attribution import attach_ids


def _ids(crisis):
    n = len(crisis)
    return pd.DataFrame({
        "test_year": 2011, "row": range(n),
        "bank_id": [f"b{i}" for i in range(n)], "year": 2011,
        "country_iso": "NLD", "crisis": crisis,
    })


def test_attach_ids_aligns_predictions():
    out = attach_ids(([0, 1, 0], [0.1, 0.9, 0.2]), _ids([0, 1, 0]))
    assert list(out["proba"]) == [0.1, 0.9, 0.2]
    assert list(out["y_true"]) == [0, 1, 0]
    assert list(out["bank_id"]) == ["b0", "b1", "b2"]


def test_ids_order_check_fails_loudly():
    with pytest.raises(ValueError):
        attach_ids(([0, 1], [0.1, 0.9]), _ids([0, 1, 0]))  # length mismatch
    with pytest.raises(ValueError):
        attach_ids(([0, 1, 0], [0.1, 0.9, 0.2]), _ids([1, 1, 0]))  # label mismatch


# ---------------------------------------------------------------------------
# E1, E2, E4, E5 (Task 6)
# ---------------------------------------------------------------------------
import numpy as np

from economic_attribution import (CEE, EURO_FROM, euro_member, indicator_directions,
                                  between_share, country_profiles, group_directions)

MODELS = ["logistic_regression", "random_forest", "xgboost", "mlp", "decision_tree", "lightgbm"]


def _synthetic(n_banks=60, countries=("AAA", "BBB", "CCC"), seed=0):
    """Panel and SHAP for two test years; shap_x falls with x in every model."""
    rng = np.random.default_rng(seed)
    rows = []
    for b in range(n_banks):
        for y in (2011, 2012):
            rows.append(dict(bank_id=f"b{b}", year=y, country_iso=countries[b % len(countries)],
                             crisis=int(b % len(countries) == 0), x=rng.normal(), z=rng.normal()))
    panel = pd.DataFrame(rows)
    shap = []
    for k, mod in enumerate(MODELS):
        s = panel[["bank_id", "year"]].copy()
        s["test_year"] = s["year"]
        s["model_name"] = mod
        s["variant"] = "baseline_t1"
        s["feature_set"] = "micro"
        s["shap_x"] = -(1 + k) * panel["x"].to_numpy()
        s["shap_z"] = 0.1 * panel["z"].to_numpy()
        shap.append(s)
    return pd.DataFrame(pd.concat(shap, ignore_index=True)), panel


def test_unused_indicator_excluded():
    shap, panel = _synthetic()
    shap.loc[shap.model_name == "mlp", "shap_x"] = 0.0
    out = indicator_directions(shap, panel, ["x", "z"]).set_index("feature")
    assert out.loc["x", "n_used"] == 5
    assert out.loc["x", "n_neg"] == 5 and out.loc["x", "n_pos"] == 0
    assert out.loc["x", "n_monotone"] == 5


def test_capital_composite_sign():
    rng = np.random.default_rng(1)
    shap, panel = _synthetic()
    panel["c_eqratio"] = rng.uniform(0.02, 0.2, len(panel))
    panel["c_leverage"] = 1 / panel["c_eqratio"]
    shap = shap.drop(columns=["shap_x", "shap_z"])
    shap["shap_c_eqratio"] = 0.0
    shap["shap_c_leverage"] = 0.0
    eq = np.tile(panel["c_eqratio"].to_numpy(), len(MODELS))
    # Separately: equity-ratio SHAP rises with the equity ratio (positive), leverage SHAP falls with it
    # strongly enough that the sum falls with the equity ratio.
    shap["shap_c_eqratio"] = 1.0 * eq
    shap["shap_c_leverage"] = -3.0 * eq
    out = indicator_directions(shap, panel, ["c_eqratio", "c_leverage"]).set_index("feature")
    assert out.loc["c_eqratio", "n_pos"] == 6  # separate sign is positive...
    assert out.loc["capital", "n_neg"] == 6  # ...but the composite falls with the equity ratio
    assert out.loc["capital", "n_pos"] == 0


def test_between_share_extremes():
    p = pd.DataFrame({"country_iso": ["A", "A", "B", "B", "C", "C"],
                      "v": [1.0, 1.0, 5.0, 5.0, 2.0, 2.0]})
    assert between_share(p, "v") == pytest.approx(1.0)
    p["v"] = [1.0, 3.0, 0.0, 4.0, 2.0, 2.0]  # every country mean is 2
    assert between_share(p, "v") == pytest.approx(0.0)


def test_euro_membership_by_year():
    assert not euro_member("EST", 2010)
    assert euro_member("EST", 2011)
    assert euro_member("GRC", 2001) and not euro_member("GRC", 2000)
    assert euro_member("DEU", 2011) and not euro_member("SWE", 2011) and not euro_member("HUN", 2011)
    assert EURO_FROM["SVK"] == 2009 and "SVN" in CEE


def test_country_profiles_top_up_down():
    shap, panel = _synthetic()
    out = country_profiles(shap, panel, ["AAA"])
    assert set(out["country_iso"]) == {"AAA"}
    assert {"feature", "z_model", "z_indicator", "top_up", "top_down"} <= set(out.columns)


def test_group_directions_counts():
    shap, panel = _synthetic()
    out = group_directions(shap, panel, {"G1": ["AAA", "BBB"], "G2": ["CCC"]}, ["x"])
    g = out.set_index("group")
    assert g.loc["G1", "n_crisis_countries"] == 1 and g.loc["G2", "n_crisis_countries"] == 0
    assert (out["n_neg"] == 6).all()
