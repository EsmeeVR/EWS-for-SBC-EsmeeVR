# Results comparison: v2-seed42

- Old: final-2026-09 @ 6434b78 (git)
- New: C:\Users\esmvr\thesis-ews-v2 (folder)
- Claim checks on AUROC, means over matched test years; material change ≥ 0.01
- Claim checks use the six models; left out (still compared cell by cell): lr_no_dummies
- Generated 02-12-2026 17:13

## Verdict

- Cells compared: **594**, identical: **146**, changed: **448**
- Largest AUROC change in one cell: +0.4170 (11d baseline_t1 lightgbm integrated 2012)
- Cells where a threshold-based metric changed: 448
- Claim changes: **34**
  - 11a baseline_t1: order of configurations: micro > integrated > macro → micro > macro > integrated
  - 11a baseline_t1: integrated beats both: 1/6 → 0/6
  - 11a baseline_t1: best configuration for decision_tree: integrated → micro
  - 11a rt1: order of configurations: integrated > macro > micro → integrated > micro > macro
  - 11a rt1: best configuration for lightgbm: macro → micro
  - 11b baseline_t1: best configuration for lightgbm: integrated → macro
  - 11b baseline_t1: best configuration for xgboost: macro → integrated
  - 11b rt1: order of configurations: integrated > micro > macro → micro > integrated > macro
  - 11b rt1: integrated beats both: 3/6 → 4/6
  - 11b rt1: best configuration for xgboost: macro → integrated
  - 11c baseline_t1: integrated beats both: 1/6 → 0/6
  - 11c baseline_t1: best configuration for random_forest: integrated → micro
  - 11c rt1: order of configurations: integrated > macro > micro → micro > integrated > macro
  - 11c rt1: integrated beats both: 4/6 → 1/6
  - 11c rt1: best configuration for lightgbm: integrated → micro
  - 11c rt1: best configuration for random_forest: integrated → micro
  - 11c rt1: best configuration for xgboost: integrated → micro
  - 11d baseline_t1: order of configurations: macro > integrated > micro → micro > macro > integrated
  - 11d baseline_t1: best configuration for decision_tree: integrated → micro
  - 11d baseline_t1: best configuration for mlp: macro → micro
  - 11d baseline_t1: best configuration for random_forest: macro → integrated
  - 11d baseline_t1: best configuration for xgboost: macro → micro
  - 11d rt1: order of configurations: integrated > macro > micro → integrated > micro > macro
  - 11d rt1: integrated beats both: 3/6 → 2/6
  - 11d rt1: best configuration for logistic_regression: micro → macro
  - 11d rt1: best configuration for xgboost: integrated → macro
  - rt2a rt2_2yr: integrated beats both: 4/6 → 3/6
  - rt2a rt2_2yr: best configuration for decision_tree: micro → macro
  - rt2a rt2_2yr: best configuration for lightgbm: integrated → micro
  - rt2b rt2_2yr: order of configurations: micro > integrated > macro → macro > integrated > micro
  - rt2b rt2_2yr: integrated beats both: 2/6 → 1/6
  - rt2b rt2_2yr: best configuration for decision_tree: micro → macro
  - rt2b rt2_2yr: best configuration for lightgbm: macro → micro
  - rt2b rt2_2yr: best configuration for random_forest: integrated → macro
- Means over models that moved by 0.01 or more: **14**
  - 11a baseline_t1 integrated: 0.664 → 0.633 (-0.031)
  - 11a baseline_t1 macro: 0.642 → 0.660 (+0.018)
  - 11a rt1 macro: 0.883 → 0.864 (-0.019)
  - 11b baseline_t1 micro: 0.714 → 0.744 (+0.029)
  - 11b rt1 integrated: 0.899 → 0.883 (-0.016)
  - 11c baseline_t1 integrated: 0.689 → 0.703 (+0.014)
  - 11c baseline_t1 macro: 0.663 → 0.698 (+0.035)
  - 11c baseline_t1 micro: 0.747 → 0.835 (+0.089)
  - 11c rt1 micro: 0.844 → 0.887 (+0.042)
  - 11d baseline_t1 macro: 0.762 → 0.780 (+0.018)
  - 11d baseline_t1 micro: 0.738 → 0.830 (+0.092)
  - 11d rt1 micro: 0.844 → 0.875 (+0.031)
  - rt2b rt2_2yr integrated: 0.917 → 0.954 (+0.037)
  - rt2b rt2_2yr macro: 0.916 → 0.957 (+0.042)
- Structural differences: **0** (see below)

## Files read

| Spec | Old | New |
|---|---|---|
| 11a | results_11a_final.xlsx | results_11a_final.xlsx |
| 11b | results_11b_final.xlsx | results_11b_final.xlsx |
| 11c | results_11c_final.xlsx | results_11c_final.xlsx |
| 11d | results_11d_final.xlsx | results_11d_final.xlsx |
| 12a | results_12a_final.xlsx | results_12a_final.xlsx |
| 12a_gran | results_12a_isolate_gran_final.xlsx | results_12a_isolate_gran_final.xlsx |
| 12b | results_12b_final.xlsx | results_12b_final.xlsx |
| 12b_gran | results_12b_isolate_gran_final.xlsx | results_12b_isolate_gran_final.xlsx |
| rt2a | results_rt2a_final.xlsx | results_rt2a_final.xlsx |
| rt2b | results_rt2b_final.xlsx | results_rt2b_final.xlsx |

## Structural differences

None.

## Per specification

### 11a · baseline_t1

Mean AUROC over models (test years 2010, 2011, 2012):

| Configuration | Old | New | Δ |
|---|---|---|---|
| micro | 0.748 | 0.746 | -0.002 |
| macro | 0.642 | 0.660 | +0.018 |
| integrated | 0.664 | 0.633 | -0.031 |

Order of configurations: micro > integrated > macro  →  **micro > macro > integrated**
Integrated beats both: 1/6  →  **0/6**

| Model | Best (old) | Best (new) | micro Δ | macro Δ | integrated Δ |
|---|---|---|---|---|---|
| decision_tree | integrated | micro ⚠ | -0.052 | +0.038 | -0.136 |
| lightgbm | micro | micro | +0.006 | +0.004 | -0.003 |
| logistic_regression | micro | micro | +0.039 | +0.007 | +0.006 |
| mlp | micro | micro | +0.002 | -0.010 | -0.012 |
| random_forest | micro | micro | +0.000 | +0.015 | +0.039 |
| xgboost | micro | micro | -0.008 | +0.054 | -0.080 |

### 11a · rt1

Mean AUROC over models (test years 2011, 2012):

| Configuration | Old | New | Δ |
|---|---|---|---|
| micro | 0.865 | 0.875 | +0.010 |
| macro | 0.883 | 0.864 | -0.019 |
| integrated | 0.884 | 0.885 | +0.000 |

Order of configurations: integrated > macro > micro  →  **integrated > micro > macro**
Integrated beats both: 3/6  (unchanged)

| Model | Best (old) | Best (new) | micro Δ | macro Δ | integrated Δ |
|---|---|---|---|---|---|
| decision_tree | micro | micro | +0.028 | +0.006 | +0.001 |
| lightgbm | macro | micro ⚠ | +0.008 | -0.091 | +0.010 |
| logistic_regression | macro | macro | -0.002 | +0.000 | +0.000 |
| mlp | integrated | integrated | -0.003 | -0.004 | -0.002 |
| random_forest | integrated | integrated | +0.008 | -0.012 | +0.001 |
| xgboost | integrated | integrated | +0.020 | -0.010 | -0.008 |

### 11b · baseline_t1

Mean AUROC over models (test years 2010, 2011, 2012):

| Configuration | Old | New | Δ |
|---|---|---|---|
| micro | 0.714 | 0.744 | +0.029 |
| macro | 0.741 | 0.746 | +0.005 |
| integrated | 0.751 | 0.757 | +0.006 |

Order of configurations: integrated > macro > micro  (unchanged)
Integrated beats both: 3/6  (unchanged)

| Model | Best (old) | Best (new) | micro Δ | macro Δ | integrated Δ |
|---|---|---|---|---|---|
| decision_tree | integrated | integrated | +0.039 | +0.003 | -0.014 |
| lightgbm | integrated | macro ⚠ | +0.055 | +0.046 | +0.005 |
| logistic_regression | micro | micro | +0.028 | -0.001 | +0.001 |
| mlp | micro | micro | +0.028 | +0.026 | -0.005 |
| random_forest | integrated | integrated | -0.013 | -0.012 | +0.027 |
| xgboost | macro | integrated ⚠ | +0.040 | -0.031 | +0.025 |

### 11b · rt1

Mean AUROC over models (test years 2011, 2012):

| Configuration | Old | New | Δ |
|---|---|---|---|
| micro | 0.885 | 0.885 | +0.001 |
| macro | 0.875 | 0.867 | -0.008 |
| integrated | 0.899 | 0.883 | -0.016 |

Order of configurations: integrated > micro > macro  →  **micro > integrated > macro**
Integrated beats both: 3/6  →  **4/6**

| Model | Best (old) | Best (new) | micro Δ | macro Δ | integrated Δ |
|---|---|---|---|---|---|
| decision_tree | micro | micro | +0.005 | +0.005 | -0.006 |
| lightgbm | micro | micro | -0.006 | -0.032 | -0.077 |
| logistic_regression | integrated | integrated | -0.002 | +0.000 | +0.000 |
| mlp | integrated | integrated | +0.020 | -0.003 | -0.004 |
| random_forest | integrated | integrated | -0.005 | +0.003 | -0.004 |
| xgboost | macro | integrated ⚠ | -0.006 | -0.021 | -0.005 |

### 11c · baseline_t1

Mean AUROC over models (test years 2011, 2012):

| Configuration | Old | New | Δ |
|---|---|---|---|
| micro | 0.747 | 0.835 | +0.089 |
| macro | 0.663 | 0.698 | +0.035 |
| integrated | 0.689 | 0.703 | +0.014 |

Order of configurations: micro > integrated > macro  (unchanged)
Integrated beats both: 1/6  →  **0/6**

| Model | Best (old) | Best (new) | micro Δ | macro Δ | integrated Δ |
|---|---|---|---|---|---|
| decision_tree | micro | micro | +0.128 | +0.046 | +0.066 |
| lightgbm | micro | micro | +0.121 | +0.150 | -0.017 |
| logistic_regression | micro | micro | +0.008 | +0.002 | +0.008 |
| mlp | micro | micro | +0.082 | +0.002 | +0.037 |
| random_forest | integrated | micro ⚠ | +0.077 | -0.006 | -0.083 |
| xgboost | micro | micro | +0.116 | +0.018 | +0.071 |

### 11c · rt1

Mean AUROC over models (test years 2011, 2012):

| Configuration | Old | New | Δ |
|---|---|---|---|
| micro | 0.844 | 0.887 | +0.042 |
| macro | 0.855 | 0.862 | +0.007 |
| integrated | 0.870 | 0.870 | +0.000 |

Order of configurations: integrated > macro > micro  →  **micro > integrated > macro**
Integrated beats both: 4/6  →  **1/6**

| Model | Best (old) | Best (new) | micro Δ | macro Δ | integrated Δ |
|---|---|---|---|---|---|
| decision_tree | micro | micro | +0.044 | -0.003 | -0.002 |
| lightgbm | integrated | micro ⚠ | +0.057 | +0.010 | -0.012 |
| logistic_regression | micro | micro | +0.000 | -0.001 | -0.000 |
| mlp | integrated | integrated | +0.036 | -0.007 | -0.000 |
| random_forest | integrated | micro ⚠ | +0.062 | +0.013 | +0.012 |
| xgboost | integrated | micro ⚠ | +0.055 | +0.031 | +0.005 |

### 11d · baseline_t1

Mean AUROC over models (test years 2011, 2012):

| Configuration | Old | New | Δ |
|---|---|---|---|
| micro | 0.738 | 0.830 | +0.092 |
| macro | 0.762 | 0.780 | +0.018 |
| integrated | 0.755 | 0.759 | +0.004 |

Order of configurations: macro > integrated > micro  →  **micro > macro > integrated**
Integrated beats both: 1/6  (unchanged)

| Model | Best (old) | Best (new) | micro Δ | macro Δ | integrated Δ |
|---|---|---|---|---|---|
| decision_tree | integrated | micro ⚠ | +0.071 | -0.003 | -0.117 |
| lightgbm | micro | micro | +0.157 | +0.149 | +0.245 |
| logistic_regression | micro | micro | -0.009 | -0.015 | -0.019 |
| mlp | macro | micro ⚠ | +0.071 | +0.002 | -0.098 |
| random_forest | macro | integrated ⚠ | +0.136 | +0.004 | +0.026 |
| xgboost | macro | micro ⚠ | +0.128 | -0.032 | -0.015 |

### 11d · rt1

Mean AUROC over models (test years 2011, 2012):

| Configuration | Old | New | Δ |
|---|---|---|---|
| micro | 0.844 | 0.875 | +0.031 |
| macro | 0.857 | 0.862 | +0.005 |
| integrated | 0.876 | 0.876 | -0.001 |

Order of configurations: integrated > macro > micro  →  **integrated > micro > macro**
Integrated beats both: 3/6  →  **2/6**

| Model | Best (old) | Best (new) | micro Δ | macro Δ | integrated Δ |
|---|---|---|---|---|---|
| decision_tree | micro | micro | +0.010 | -0.026 | +0.000 |
| lightgbm | micro | micro | +0.030 | +0.053 | -0.003 |
| logistic_regression | micro | macro ⚠ | -0.009 | +0.000 | -0.002 |
| mlp | integrated | integrated | +0.079 | +0.002 | +0.007 |
| random_forest | integrated | integrated | +0.057 | -0.004 | -0.003 |
| xgboost | integrated | macro ⚠ | +0.017 | +0.005 | -0.004 |

### 12a · macro_standalone

Mean AUROC over models (test years 2008, 2009, 2010, 2011, 2012):

| Configuration | Old | New | Δ |
|---|---|---|---|
| macro | 0.623 | 0.623 | +0.000 |

### 12a · rt1

Mean AUROC over models (test years 2008, 2009, 2010, 2011, 2012):

| Configuration | Old | New | Δ |
|---|---|---|---|
| macro | 0.597 | 0.597 | +0.000 |

### 12a_gran · macro_standalone

Mean AUROC over models (test years 2010, 2011, 2012):

| Configuration | Old | New | Δ |
|---|---|---|---|
| macro | 0.666 | 0.666 | +0.000 |

### 12a_gran · rt1

Mean AUROC over models (test years 2011, 2012):

| Configuration | Old | New | Δ |
|---|---|---|---|
| macro | 0.761 | 0.761 | +0.000 |

### 12b · macro_standalone

Mean AUROC over models (test years 2001, 2002, 2008, 2009, 2010, 2011, 2012):

| Configuration | Old | New | Δ |
|---|---|---|---|
| macro | 0.669 | 0.670 | +0.001 |

### 12b · rt1

Mean AUROC over models (test years 2001, 2002, 2008, 2009, 2010, 2011, 2012):

| Configuration | Old | New | Δ |
|---|---|---|---|
| macro | 0.619 | 0.615 | -0.004 |

### 12b_gran · macro_standalone

Mean AUROC over models (test years 2010, 2011, 2012):

| Configuration | Old | New | Δ |
|---|---|---|---|
| macro | 0.690 | 0.690 | +0.000 |

### 12b_gran · rt1

Mean AUROC over models (test years 2011, 2012):

| Configuration | Old | New | Δ |
|---|---|---|---|
| macro | 0.827 | 0.827 | +0.000 |

### rt2a · rt2_2yr

Mean AUROC over models (test years 2007):

| Configuration | Old | New | Δ |
|---|---|---|---|
| micro | 0.942 | 0.937 | -0.005 |
| macro | 0.948 | 0.951 | +0.003 |
| integrated | 0.957 | 0.956 | -0.001 |

Order of configurations: integrated > macro > micro  (unchanged)
Integrated beats both: 4/6  →  **3/6**

| Model | Best (old) | Best (new) | micro Δ | macro Δ | integrated Δ |
|---|---|---|---|---|---|
| decision_tree | micro | macro ⚠ | -0.052 | -0.002 | -0.000 |
| lightgbm | integrated | micro ⚠ | +0.023 | -0.007 | -0.003 |
| logistic_regression | micro | micro | +0.000 | +0.000 | +0.000 |
| mlp | integrated | integrated | -0.024 | -0.000 | -0.002 |
| random_forest | integrated | integrated | +0.002 | +0.029 | +0.002 |
| xgboost | integrated | integrated | +0.023 | -0.000 | -0.002 |

### rt2b · rt2_2yr

Mean AUROC over models (test years 2007):

| Configuration | Old | New | Δ |
|---|---|---|---|
| micro | 0.944 | 0.937 | -0.008 |
| macro | 0.916 | 0.957 | +0.042 |
| integrated | 0.917 | 0.954 | +0.037 |

Order of configurations: micro > integrated > macro  →  **macro > integrated > micro**
Integrated beats both: 2/6  →  **1/6**

| Model | Best (old) | Best (new) | micro Δ | macro Δ | integrated Δ |
|---|---|---|---|---|---|
| decision_tree | micro | macro ⚠ | -0.073 | +0.233 | +0.233 |
| lightgbm | macro | micro ⚠ | +0.022 | +0.002 | -0.000 |
| logistic_regression | micro | micro | +0.000 | +0.000 | +0.000 |
| mlp | integrated | integrated | -0.022 | +0.001 | -0.001 |
| random_forest | integrated | macro ⚠ | +0.000 | +0.021 | -0.004 |
| xgboost | macro | macro | +0.028 | -0.005 | -0.003 |
