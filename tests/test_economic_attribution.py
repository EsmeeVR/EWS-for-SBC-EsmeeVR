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
