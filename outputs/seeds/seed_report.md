# Results over 5 seeds: 7, 13, 27, 42, 99

Metric: AUROC, mean over test years, then over the six models. A claim is robust when it holds in every seed.

## 11a · baseline_t1

| Configuration | Mean over seeds | Lowest | Highest |
|---|---|---|---|
| micro | 0.743 | 0.738 | 0.747 |
| macro | 0.661 | 0.648 | 0.672 |
| integrated | 0.655 | 0.623 | 0.685 |

Order of the means over seeds: **micro > macro > integrated**
Best configuration: **micro in every seed**
Orders seen across seeds: micro > integrated > macro; micro > macro > integrated
Integrated beats both: 0 to 1 of 6 models · micro best: 5 to 6 of 6 models

## 11a · rt1

| Configuration | Mean over seeds | Lowest | Highest |
|---|---|---|---|
| micro | 0.874 | 0.873 | 0.875 |
| macro | 0.866 | 0.863 | 0.869 |
| integrated | 0.882 | 0.877 | 0.885 |

Order of the means over seeds: **integrated > micro > macro**
Best configuration: **integrated in every seed**
Orders seen across seeds: integrated > micro > macro
Integrated beats both: 2 to 3 of 6 models · micro best: 2 to 2 of 6 models

## 11b · baseline_t1

| Configuration | Mean over seeds | Lowest | Highest |
|---|---|---|---|
| micro | 0.747 | 0.740 | 0.757 |
| macro | 0.748 | 0.736 | 0.755 |
| integrated | 0.752 | 0.746 | 0.757 |

Order of the means over seeds: **integrated > macro > micro**
Best configuration: **varies across seeds** (13: macro, 27: macro, 42: integrated, 7: integrated, 99: micro)
Orders seen across seeds: integrated > macro > micro; integrated > micro > macro; macro > integrated > micro; macro > micro > integrated; micro > macro > integrated
Integrated beats both: 1 to 3 of 6 models · micro best: 2 to 3 of 6 models

## 11b · rt1

| Configuration | Mean over seeds | Lowest | Highest |
|---|---|---|---|
| micro | 0.884 | 0.882 | 0.885 |
| macro | 0.868 | 0.864 | 0.871 |
| integrated | 0.882 | 0.879 | 0.883 |

Order of the means over seeds: **micro > integrated > macro**
Best configuration: **varies across seeds** (13: micro, 27: integrated, 42: micro, 7: micro, 99: micro)
Orders seen across seeds: integrated > micro > macro; micro > integrated > macro
Integrated beats both: 3 to 4 of 6 models · micro best: 2 to 2 of 6 models

## 11c · baseline_t1

| Configuration | Mean over seeds | Lowest | Highest |
|---|---|---|---|
| micro | 0.831 | 0.818 | 0.840 |
| macro | 0.680 | 0.653 | 0.698 |
| integrated | 0.702 | 0.694 | 0.712 |

Order of the means over seeds: **micro > integrated > macro**
Best configuration: **micro in every seed**
Orders seen across seeds: micro > integrated > macro
Integrated beats both: 0 to 1 of 6 models · micro best: 5 to 6 of 6 models

## 11c · rt1

| Configuration | Mean over seeds | Lowest | Highest |
|---|---|---|---|
| micro | 0.888 | 0.886 | 0.889 |
| macro | 0.860 | 0.854 | 0.864 |
| integrated | 0.865 | 0.861 | 0.871 |

Order of the means over seeds: **micro > integrated > macro**
Best configuration: **micro in every seed**
Orders seen across seeds: micro > integrated > macro
Integrated beats both: 1 to 2 of 6 models · micro best: 4 to 5 of 6 models

## 11d · baseline_t1

| Configuration | Mean over seeds | Lowest | Highest |
|---|---|---|---|
| micro | 0.828 | 0.823 | 0.831 |
| macro | 0.768 | 0.742 | 0.790 |
| integrated | 0.765 | 0.755 | 0.782 |

Order of the means over seeds: **micro > macro > integrated**
Best configuration: **micro in every seed**
Orders seen across seeds: micro > integrated > macro; micro > macro > integrated
Integrated beats both: 0 to 2 of 6 models · micro best: 4 to 5 of 6 models

## 11d · rt1

| Configuration | Mean over seeds | Lowest | Highest |
|---|---|---|---|
| micro | 0.874 | 0.872 | 0.876 |
| macro | 0.864 | 0.853 | 0.874 |
| integrated | 0.874 | 0.868 | 0.881 |

Order of the means over seeds: **micro > integrated > macro**
Best configuration: **varies across seeds** (13: integrated, 27: integrated, 42: integrated, 7: micro, 99: micro)
Orders seen across seeds: integrated > micro > macro; micro > integrated > macro; micro > macro > integrated
Integrated beats both: 2 to 2 of 6 models · micro best: 2 to 2 of 6 models

## 12a · macro_standalone

| Configuration | Mean over seeds | Lowest | Highest |
|---|---|---|---|
| macro | 0.626 | 0.613 | 0.646 |

## 12a · rt1

| Configuration | Mean over seeds | Lowest | Highest |
|---|---|---|---|
| macro | 0.596 | 0.592 | 0.602 |

## 12a_gran · macro_standalone

| Configuration | Mean over seeds | Lowest | Highest |
|---|---|---|---|
| macro | 0.657 | 0.645 | 0.666 |

## 12a_gran · rt1

| Configuration | Mean over seeds | Lowest | Highest |
|---|---|---|---|
| macro | 0.758 | 0.751 | 0.761 |

## 12b · macro_standalone

| Configuration | Mean over seeds | Lowest | Highest |
|---|---|---|---|
| macro | 0.676 | 0.670 | 0.685 |

## 12b · rt1

| Configuration | Mean over seeds | Lowest | Highest |
|---|---|---|---|
| macro | 0.628 | 0.615 | 0.636 |

## 12b_gran · macro_standalone

| Configuration | Mean over seeds | Lowest | Highest |
|---|---|---|---|
| macro | 0.687 | 0.679 | 0.691 |

## 12b_gran · rt1

| Configuration | Mean over seeds | Lowest | Highest |
|---|---|---|---|
| macro | 0.828 | 0.822 | 0.834 |
