"""Economic attribution (E3): read-only tool over a run's saved outputs; it writes aggregates only.

It never refits a model and never changes the stored predictions. Stored predictions are matched
to banks through the test_ids.parquet that the modelling notebooks write next to proba_store_final.pkl.
"""
import numpy as np
import pandas as pd


def attach_ids(proba, ids):
    """Attach identifiers to one proba_store value for one test year.

    proba : (y_true_list, y_proba_list) as stored in proba_store.
    ids   : the test_ids rows of that test year, sorted by `row`.
    Returns ids plus columns y_true and proba. Raises ValueError when the lengths differ or when
    ids.crisis differs from the stored y_true anywhere (the row order would then be wrong).
    """
    y_true, y_proba = proba
    ids = ids.reset_index(drop=True)
    if not (len(y_true) == len(y_proba) == len(ids)):
        raise ValueError(
            f"length mismatch: y_true={len(y_true)}, proba={len(y_proba)}, ids={len(ids)}")
    y_true = np.asarray(y_true)
    if not np.array_equal(ids["crisis"].to_numpy().astype(int), y_true.astype(int)):
        raise ValueError("ids.crisis differs from stored y_true: row order does not match")
    out = ids.copy()
    out["y_true"] = y_true
    out["proba"] = np.asarray(y_proba, dtype=float)
    return out
