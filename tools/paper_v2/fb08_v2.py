"""#11 (Laura): ORBIS coverage. Step 1, the sample side: total assets of the banks in the estimation sample per
country and balance-sheet year, to be divided by the ECB aggregate (step 2, once the ECB file is in).

Read-only on the v2 seed-42 tree. Total assets are taken from the raw ORBIS values before cleaning and imputation
(micro_fullpanel_preclean.parquet, millions of EUR, consolidated accounts C1/C2), for the banks that enter the
bank-year panels (me_merged_base = one-year lag, me_merged_base_lag2 = two-year lag). The year is the
balance-sheet year, not the year the observation is used to predict.

Output: feedback-oct/outputs/fb08/fb08_orbis_assets.xlsx

v2 copy (06-12-2026): reads the v2 seed-42 panel; the raw ECB CSV is read in place from the old outputs/fb08 folder (external data, read-only); writes under outputs/v2/fb08/. Computation unchanged.
"""
import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v2paths  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")

REPO = v2paths.MAIN
out = v2paths.out
# raw ECB download (external data, not a model output); lives only in the old fb08 folder, read in place
ECB_RAW = v2paths.FB / "outputs" / "fb08" / "ecb_cbd2_total_assets_raw.csv"

raw = pd.read_parquet(REPO / "data/micro/preclean/micro_fullpanel_preclean.parquet",
                      columns=["bank_id", "country_iso", "year", "Total assets EUR"])
raw = raw.rename(columns={"Total assets EUR": "assets_eur_mn"})
sheets = {}
for label, panel in [("lag1", "me_merged_base"), ("lag2", "me_merged_base_lag2")]:
    banks = pd.read_parquet(REPO / f"data/engineered/parquet_saves/{panel}.parquet", columns=["bank_id"]).bank_id.unique()
    d = raw[raw.bank_id.isin(banks)]
    g = d.groupby(["country_iso", "year"]).agg(n_banks=("bank_id", "nunique"),
                                               n_with_assets=("assets_eur_mn", "count"),
                                               assets_eur_mn=("assets_eur_mn", "sum")).reset_index()
    sheets[f"{label}_long"] = g
    sheets[f"{label}_assets_wide"] = g.pivot(index="country_iso", columns="year", values="assets_eur_mn").round(0)
    print(f"{label}: {len(banks)} banks, {g.country_iso.nunique()} countries, years {g.year.min()}-{g.year.max()}, "
          f"missing assets {d.assets_eur_mn.isna().sum()} of {len(d)} bank-years")

with pd.ExcelWriter(out("fb08", "fb08_orbis_assets.xlsx")) as xl:
    for k, v in sheets.items():
        v.to_excel(xl, sheet_name=k)
print(sheets["lag1_assets_wide"].to_string())

# ============================ step 2: coverage against the ECB ============================
# ECB Consolidated Banking Data (CBD2), total assets, consolidated, all banks, EUR, quarterly, fetched 30-10-2026:
# https://data-api.ecb.europa.eu/service/data/CBD2/Q.<25 countries>.W0.11+66+67._Z._Z.A.A.A0000._X.ALL.CA._Z.LE._T.EUR
# 11 = domestic banks, 66 = foreign-controlled subsidiaries and branches, 67 = both (the denominator).
# UNIT_MULT 3 = thousands of EUR. Q4 is the year-end value. The series start in 2007 Q4.
ecb = pd.read_csv(ECB_RAW)
ecb = ecb[ecb.TIME_PERIOD.str.endswith("Q4")].assign(year=lambda d: d.TIME_PERIOD.str[:4].astype(int),
                                                     ecb_eur_mn=lambda d: d.OBS_VALUE / 1000)
ecb = ecb.pivot_table(index=["REF_AREA", "year"], columns="CB_REP_SECTOR", values="ecb_eur_mn")
ecb.columns = [f"ecb_{c}" for c in ecb.columns]
ecb.index.names = ["country_iso", "year"]
cov_sheets = {}
for label in ["lag1", "lag2"]:
    g = sheets[f"{label}_long"].set_index(["country_iso", "year"])
    c = g.join(ecb, how="inner")
    assert c.index.is_unique and len(c) <= len(g)
    c["coverage_all"] = c.assets_eur_mn / c.ecb_67
    c["coverage_domestic"] = c.assets_eur_mn / c.ecb_11
    c = c[c.index.get_level_values("year") <= 2017]
    cov_sheets[f"{label}_coverage_long"] = c.reset_index()
    cov_sheets[f"{label}_coverage_wide"] = c.coverage_all.unstack("year").sort_index(axis=1).round(2)
with pd.ExcelWriter(out("fb08", "fb08_orbis_coverage.xlsx")) as xl:
    for k, v in cov_sheets.items():
        v.to_excel(xl, sheet_name=k)
print("\nCoverage = ORBIS sample total assets / ECB CBD2 total assets (domestic + foreign-controlled), lag-1 sample")
print(cov_sheets["lag1_coverage_wide"].to_string())
