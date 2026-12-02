import pandas as pd
import pytest

from pathlib import Path

from economic_attribution import attach_ids, run_label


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


def test_country_profiles_top3_follows_pooled_std():
    """E2 ruling: top_up ranks by z_model (pooled SHAP std), not by z_indicator."""
    shap, panel = _synthetic()
    shap = shap.drop(columns=["shap_x", "shap_z"])
    aaa = shap.merge(panel[["bank_id", "year", "country_iso"]], on=["bank_id", "year"]).country_iso.eq("AAA")
    aaa = aaa.to_numpy()
    # In AAA every indicator pushes up; a has a small mean but a tiny own std, b/c/d larger means and
    # a large own std (the other countries carry large negative values).
    for col, up, other in [("shap_a", 0.1, -0.1), ("shap_b", 1.0, -3.0),
                           ("shap_c", 0.9, -3.0), ("shap_d", 0.8, -3.0)]:
        shap[col] = np.where(aaa, up, other)
    out = country_profiles(shap, panel, ["AAA"]).set_index("feature")
    assert out.z_indicator.idxmax() == "a"  # by the indicator's own std, a would rank first
    assert set(out.index[out.top_up.notna()]) == {"b", "c", "d"}  # pooled std ranks by mean SHAP
    assert out.loc["b", "top_up"] == 1


# ---------------------------------------------------------------------------
# E3 false alarms (Task 7)
# ---------------------------------------------------------------------------
from economic_attribution import loss_threshold, false_alarms


@pytest.mark.parametrize("y, p, alpha, tau", [
    # L(0.35) = L(0.8) = 0.25: tie, the highest threshold wins
    ([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8], 0.5, 0.8),
    ([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8], 0.8, 0.35),
    # crisis bank has the lowest score: alarm on everything (L=0.3) beats never alarming (L=0.7)
    ([0, 0, 0, 1], [0.5, 0.6, 0.7, 0.2], 0.7, 0.2),
])
def test_loss_threshold_matches_fb05(y, p, alpha, tau):
    assert loss_threshold(np.array(y), np.array(p), alpha) == pytest.approx(tau)


def test_loss_threshold_never_alarm_candidate():
    # all crises below all non-crises, alpha small: never alarm (max + 1e-9)
    tau = loss_threshold(np.array([0, 1]), np.array([0.9, 0.1]), 0.2)
    assert tau > 0.9


def test_false_alarm_counts():
    store = {}
    rows = []
    for k, mod in enumerate(MODELS):
        # 2010: threshold 0.6 for every alpha (perfect separation at 0.6)
        store[(mod, "micro", 2010, "baseline_t1")] = ([0, 1], [0.2, 0.6])
        # 2011: AAA (2 banks) above 0.6 in four models, BBB (2 banks) below in all; CCC is a crisis country
        hi = 0.7 if k < 4 else 0.1
        store[(mod, "micro", 2011, "baseline_t1")] = ([0, 0, 0, 0, 1], [hi, hi, 0.1, 0.1, 0.9])
    store[("lr_no_dummies", "micro", 2010, "baseline_t1")] = ([0, 1], [0.2, 0.6])
    store[("lr_no_dummies", "micro", 2011, "baseline_t1")] = ([0, 0, 0, 0, 1], [0.9] * 5)
    for t, countries, crisis in [(2010, ["AAA", "CCC"], [0, 1]),
                                 (2011, ["AAA", "AAA", "BBB", "BBB", "CCC"], [0, 0, 0, 0, 1])]:
        for i, (c, y) in enumerate(zip(countries, crisis)):
            rows.append(dict(test_year=t, row=i, bank_id=f"{c}{i}", year=t, country_iso=c, crisis=y))
    ids = pd.DataFrame(rows)
    out = false_alarms(store, ids, None, None, alphas=(0.7, 0.8, 0.9), spec="11a")
    assert set(out.alpha) == {0.7, 0.8, 0.9}
    assert set(out.year) == {2011}  # 2010 has no stored predecessor
    assert "CCC" not in set(out.country)  # crisis country-years are not false alarms
    n = out.set_index(["alpha", "country"]).n_models_flagging
    for a in (0.7, 0.8, 0.9):
        assert n[(a, "AAA")] == 4 and n[(a, "BBB")] == 0
    assert (out.n_models == 6).all()  # lr_no_dummies is not one of the six models


def test_false_alarm_profile_attached():
    """Flagged country-years (>= 3 models) get the E2 top_up / top_down; others stay empty."""
    shap, panel = _synthetic()  # AAA is the crisis country; shap_x = -(1+k) x
    store, rows = {}, []
    for t in (2011, 2012):
        p = panel[panel.year == t].reset_index(drop=True)
        rows.append(p.assign(test_year=t, row=range(len(p)))[
            ["test_year", "row", "bank_id", "year", "country_iso", "crisis"]])
        for mod in MODELS:
            # BBB banks score 0.7, CCC 0.1, AAA (crisis) 0.9: threshold from 2011 is 0.9 at every alpha,
            # so in 2012 nothing is flagged; give 2011 a lower crisis score to flag BBB in 2012.
            score = p.country_iso.map({"AAA": 0.9 if t == 2012 else 0.6, "BBB": 0.7, "CCC": 0.1})
            store[(mod, "micro", t, "baseline_t1")] = (p.crisis.tolist(), score.tolist())
    ids = pd.DataFrame(pd.concat(rows, ignore_index=True))
    out = false_alarms(store, ids, shap, panel, alphas=(0.8,), spec="11a")
    r = out.set_index("country")
    assert r.loc["BBB", "n_models_flagging"] == 6 and r.loc["CCC", "n_models_flagging"] == 0
    assert r.loc["BBB", "top_up"] != "" or r.loc["BBB", "top_down"] != ""
    assert r.loc["CCC", "top_up"] == "" and r.loc["CCC", "top_down"] == ""


def test_run_label_nonempty_for_relative_path(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert run_label(Path(".")) == tmp_path.name != ""
