Economic attribution (spec section 5): E1, E2, E3, E4, E5.
DESCRIPTIVE, NOT PRE-REGISTERED. These tables do not change the models or the main results.

Variant: baseline_t1. Test years: [2011, 2012]. Configurations: micro, integrated.
Runs (seed column = folder name): ., ..\thesis-ews-v2-s7, ..\thesis-ews-v2-s13, ..\thesis-ews-v2-s27, ..\thesis-ews-v2-s99
Inputs (each run's own SHAP values and its own panels):
  outputs\attribution\outputs_11a\shap_values_11a.parquet
  data\engineered\parquet_saves\me_merged_base.parquet
  ..\thesis-ews-v2-s7\outputs\attribution\outputs_11a\shap_values_11a.parquet
  ..\thesis-ews-v2-s7\data\engineered\parquet_saves\me_merged_base.parquet
  ..\thesis-ews-v2-s13\outputs\attribution\outputs_11a\shap_values_11a.parquet
  ..\thesis-ews-v2-s13\data\engineered\parquet_saves\me_merged_base.parquet
  ..\thesis-ews-v2-s27\outputs\attribution\outputs_11a\shap_values_11a.parquet
  ..\thesis-ews-v2-s27\data\engineered\parquet_saves\me_merged_base.parquet
  ..\thesis-ews-v2-s99\outputs\attribution\outputs_11a\shap_values_11a.parquet
  ..\thesis-ews-v2-s99\data\engineered\parquet_saves\me_merged_base.parquet
  outputs\attribution\outputs_11c\shap_values_11c.parquet
  data\engineered\parquet_saves\me_merged_base_lag2.parquet
  ..\thesis-ews-v2-s7\outputs\attribution\outputs_11c\shap_values_11c.parquet
  ..\thesis-ews-v2-s7\data\engineered\parquet_saves\me_merged_base_lag2.parquet
  ..\thesis-ews-v2-s13\outputs\attribution\outputs_11c\shap_values_11c.parquet
  ..\thesis-ews-v2-s13\data\engineered\parquet_saves\me_merged_base_lag2.parquet
  ..\thesis-ews-v2-s27\outputs\attribution\outputs_11c\shap_values_11c.parquet
  ..\thesis-ews-v2-s27\data\engineered\parquet_saves\me_merged_base_lag2.parquet
  ..\thesis-ews-v2-s99\outputs\attribution\outputs_11c\shap_values_11c.parquet
  ..\thesis-ews-v2-s99\data\engineered\parquet_saves\me_merged_base_lag2.parquet
  outputs\attribution\outputs_11b\shap_values_11b.parquet
  data\engineered\parquet_saves\me_merged_robust.parquet
  ..\thesis-ews-v2-s7\outputs\attribution\outputs_11b\shap_values_11b.parquet
  ..\thesis-ews-v2-s7\data\engineered\parquet_saves\me_merged_robust.parquet
  ..\thesis-ews-v2-s13\outputs\attribution\outputs_11b\shap_values_11b.parquet
  ..\thesis-ews-v2-s13\data\engineered\parquet_saves\me_merged_robust.parquet
  ..\thesis-ews-v2-s27\outputs\attribution\outputs_11b\shap_values_11b.parquet
  ..\thesis-ews-v2-s27\data\engineered\parquet_saves\me_merged_robust.parquet
  ..\thesis-ews-v2-s99\outputs\attribution\outputs_11b\shap_values_11b.parquet
  ..\thesis-ews-v2-s99\data\engineered\parquet_saves\me_merged_robust.parquet
  outputs\attribution\outputs_11d\shap_values_11d.parquet
  data\engineered\parquet_saves\me_merged_robust_lag2.parquet
  ..\thesis-ews-v2-s7\outputs\attribution\outputs_11d\shap_values_11d.parquet
  ..\thesis-ews-v2-s7\data\engineered\parquet_saves\me_merged_robust_lag2.parquet
  ..\thesis-ews-v2-s13\outputs\attribution\outputs_11d\shap_values_11d.parquet
  ..\thesis-ews-v2-s13\data\engineered\parquet_saves\me_merged_robust_lag2.parquet
  ..\thesis-ews-v2-s27\outputs\attribution\outputs_11d\shap_values_11d.parquet
  ..\thesis-ews-v2-s27\data\engineered\parquet_saves\me_merged_robust_lag2.parquet
  ..\thesis-ews-v2-s99\outputs\attribution\outputs_11d\shap_values_11d.parquet
  ..\thesis-ews-v2-s99\data\engineered\parquet_saves\me_merged_robust_lag2.parquet

Files (one per analysis and spec; columns spec/config/kind identify the rows):
  e3_false_alarm_counts_11a.csv
  e3_false_alarm_profiles_11a.csv
  e3_thresholds_11a.csv
  e1_directions_11a.csv
  e2_country_profiles_11a.csv
  e4_west_cee_11a.csv
  e5_euro_11a.csv
  e5_overlap_11a.csv
  e3_false_alarm_counts_11c.csv
  e3_false_alarm_profiles_11c.csv
  e3_thresholds_11c.csv
  e1_directions_11c.csv
  e2_country_profiles_11c.csv
  e4_west_cee_11c.csv
  e5_euro_11c.csv
  e5_overlap_11c.csv
  e3_false_alarm_counts_11b.csv
  e3_false_alarm_profiles_11b.csv
  e3_thresholds_11b.csv
  e1_directions_11b.csv
  e2_country_profiles_11b.csv
  e4_west_cee_11b.csv
  e5_euro_11b.csv
  e5_overlap_11b.csv
  e3_false_alarm_counts_11d.csv
  e3_false_alarm_profiles_11d.csv
  e3_thresholds_11d.csv
  e1_directions_11d.csv
  e2_country_profiles_11d.csv
  e4_west_cee_11d.csv
  e5_euro_11d.csv
  e5_overlap_11d.csv

Definitions:
  share: within-model share of mean |SHAP| over all features of the configuration, mean over fits;
    rank over all features (macro included in integrated), rank_bank over bank-level indicators only;
    rank_min / rank_max over seeds.
  n_neg / n_pos: fits with Spearman rho(value, SHAP) < 0 / > 0. n_used excludes fits whose SHAP std
    is 0 for the indicator (the model never uses it); those count neither as a sign nor as monotone.
  n_monotone: quintile profile (fb23) without reversal, tolerance 10% of the profile's range.
  q1..q5: quintile profile, mean SHAP / that fit's SHAP std for the indicator, median over used fits.
  between_share: variance of country means / total variance of the indicator, panel rows in the test years.
  rho_within: Spearman rho after subtracting the country mean from value and SHAP (median over fits).
  reportable_neg / reportable_pos: seeds in which the NB15 cell 61 rule holds (|median rho| > 0.30,
    >= 5 of 6 models agree in sign, >= 80% of evaluable models monotone; fb21 implementation).
    direction: the rule's direction when it holds in every seed, else 'not reportable'.
  capital: rho(equity ratio, SHAP_leverage + SHAP_equity ratio); separate signs are not findings.
  kind: bank = bank-level indicator, macro = macro indicator (integrated only, listed for reference),
    composite = capital row.
  E2 z_model: mean SHAP over the country's bank-years / std of all the model's SHAP values (all features,
    all bank-years), median over fits; top_up / top_down rank bank-level indicators only.
    z_indicator: the same mean divided by the indicator's own SHAP std (fb23 scale), for reference.
  E2 crisis countries: crisis == 1 in any test year.
  E4: CEE = BGR CZE EST HRV HUN LTU LVA POL ROU SVN SVK; West = AUT BEL DEU DNK ESP FIN FRA GRC IRL ITA LUX NLD PRT SWE.
  E5: euro membership in the data year (EURO_FROM in the code); constant within the window.
  E3 (alpha 0.7, 0.8, 0.9): a non-crisis country-year is flagged by a model when
    the mean of its banks' predicted probabilities is >= that model's loss-rule threshold (alarm when
    p >= tau, minimising alpha*MR + (1-alpha)*FAR, ties to the highest threshold; fb05 rule). The
    threshold for test year t is minimised on the same model, configuration and variant's stored
    predictions for year t-1. Lag 1 (11a/11b): 2011 uses 2010, 2012 uses 2011. Lag 2 (11c/11d): E3
    covers 2012 only, because the first test year 2011 has no stored predecessor.
    e3_false_alarm_counts: every non-crisis country-year with n_models_flagging (of the six models;
    lr_no_dummies excluded), also when 0. mean_proba_median / tau_median: median over the models.
    e3_false_alarm_profiles / top_up, top_down: E2 profile of country-years flagged by >= 3 of 6 models
    (the country-year's own bank-years; z_model = model's pooled SHAP std over the window; macro
    configuration ranks all its indicators, micro/integrated rank bank-level indicators only).
    e3_thresholds: tau per alpha, configuration, model and test year (ref_year = year it was fitted on).
    E3 needs test_ids.parquet next to proba_store_final.pkl; runs without it are skipped (see Notes).

Notes:
  11a: crisis countries by region x euro: CEE/euro: SVN; CEE/non-euro: HUN LVA; West/euro: AUT BEL ESP GRC IRL LUX PRT
  11c: E3 covers test years [2012] only; [2011] have no stored predecessor year for the threshold (lag 2: the first test year, 2011, has none)
  11c: crisis countries by region x euro: CEE/euro: SVN; CEE/non-euro: HUN LVA; West/euro: AUT BEL ESP GRC IRL LUX PRT
  11b: crisis countries by region x euro: CEE/euro: SVN; CEE/non-euro: HUN LVA; West/euro: AUT BEL ESP GRC IRL LUX PRT
  11d: E3 covers test years [2012] only; [2011] have no stored predecessor year for the threshold (lag 2: the first test year, 2011, has none)
  11d: crisis countries by region x euro: CEE/euro: SVN; CEE/non-euro: HUN LVA; West/euro: AUT BEL ESP GRC IRL LUX PRT
