from pathlib import Path

import pandas as pd
import pytest

from ews_micro import apply_entity_screen, load_entity_screen

ROOT = Path(__file__).resolve().parents[1]
SCREEN = ROOT / "data" / "micro" / "entity_screen.csv"
RAW_XLSX = ROOT / "data" / "micro" / "raw" / "orbis_MICRO_all_EU25_m_EUR_1996_2017.xlsx"

LA_CAIXA, CAIXABANK = "ESG58899998", "ESA08663619"
CECA, CECABANK = "ESG28206936", "ESA86436011"
PATRIA_OLD, PATRIA_NEW = "RO11447021", "RO4786360"


def test_every_named_entity_resolves():
    if not RAW_XLSX.exists():
        pytest.skip("licensed ORBIS extract not present")
    screen = load_entity_screen(SCREEN)
    raw = pd.read_excel(RAW_XLSX, sheet_name="Results",
                        usecols=["Company name Latin alphabet", "BvD ID number"])
    names = raw.drop_duplicates("BvD ID number").set_index("BvD ID number")["Company name Latin alphabet"]
    missing = set(screen["bank_id"]) - set(names.index)
    assert not missing, f"bank_ids not in the extract: {missing}"
    for bid, name in zip(screen["bank_id"], screen["name"]):
        assert names[bid].strip() == name, f"{bid}: '{name}' != '{names[bid]}'"
    assert screen["bank_id"].is_unique


def _lag1(df):
    past = df[["bank_id", "year", "v"]].copy()
    past["year"] += 1
    return df[["bank_id", "year"]].merge(past, on=["bank_id", "year"], how="left")


def test_drop_years_keeps_lags():
    panel = pd.DataFrame({"bank_id": ["X"] * 3 + ["Y"] * 3,
                          "year": [2009, 2010, 2011] * 2,
                          "v": [1.0, 2.0, 3.0, 10.0, 20.0, 30.0]})
    lagged = _lag1(panel)
    screen = pd.DataFrame({"bank_id": ["X"], "name": ["x"], "action": ["drop_years"],
                           "years": ["2010-2010"], "reason": ["r"], "source": ["s"]})
    out, log = apply_entity_screen(lagged, screen, "years")
    assert not ((out["bank_id"] == "X") & (out["year"] == 2010)).any()
    assert out.loc[(out["bank_id"] == "X") & (out["year"] == 2011), "v"].item() == 2.0
    assert len(out) == len(lagged) - 1
    assert list(zip(log["bank_id"], log["year"])) == [("X", 2010)]


def test_entity_stage_drops_every_year_and_ignores_year_rows():
    panel = pd.DataFrame({"bank_id": ["A", "A", "B", "B"], "year": [2010, 2011, 2010, 2011]})
    screen = pd.DataFrame({"bank_id": ["A", "B"], "name": ["a", "b"], "action": ["drop", "drop_years"],
                           "years": ["", "2011-2011"], "reason": ["r", "r"], "source": ["s", "s"]})
    out, log = apply_entity_screen(panel, screen, "entity")
    assert set(out["bank_id"]) == {"B"} and len(out) == 2
    assert len(log) == 2


def test_load_rejects_unknown_action(tmp_path):
    p = tmp_path / "s.csv"
    p.write_text("bank_id,name,action,years,reason,source\nA,a,remove,,r,s\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_entity_screen(p)


def test_no_double_years_after_screen():
    screen = load_entity_screen(SCREEN)
    # stylised coverage (contiguous spans); the real RO11447021 panel has 2011, 2013, 2015, 2016 only.
    # What matters here is the 2016 overlap row, which the screen must drop
    coverage = {LA_CAIXA: (2005, 2017), CAIXABANK: (2008, 2017), CECA: (2005, 2017),
                CECABANK: (2011, 2017), PATRIA_OLD: (2011, 2016), PATRIA_NEW: (2016, 2017)}
    rows = [(b, y) for b, (lo, hi) in coverage.items() for y in range(lo, hi + 1)]
    panel = pd.DataFrame(rows, columns=["bank_id", "year"])
    out, _ = apply_entity_screen(panel, screen, "entity")
    out, _ = apply_entity_screen(out, screen, "years")
    for a, b in [(LA_CAIXA, CAIXABANK), (CECA, CECABANK), (PATRIA_OLD, PATRIA_NEW)]:
        ya = set(out.loc[out["bank_id"] == a, "year"])
        yb = set(out.loc[out["bank_id"] == b, "year"])
        before = set(panel.loc[panel["bank_id"].isin([a, b]), "year"])
        assert not ya & yb, f"{a}/{b} both present in {sorted(ya & yb)}"
        assert ya | yb == before, f"{a}/{b}: a year lost both entities"
