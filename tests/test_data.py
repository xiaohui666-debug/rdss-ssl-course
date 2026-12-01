import json

import numpy as np
import pytest

from rdss.data import load_indices, save_indices


def test_save_and_load_indices_roundtrip(tmp_path) -> None:
    path = tmp_path / "indices" / "random_m250_seed0.json"
    indices = np.array([3, 7, 11], dtype=np.int64)

    save_indices(path, indices, extra={"method": "random"})
    loaded = load_indices(path)

    np.testing.assert_array_equal(loaded, indices)
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["method"] == "random"


def test_load_indices_rejects_empty_selection(tmp_path) -> None:
    path = tmp_path / "empty.json"
    path.write_text(json.dumps({"count": 0, "indices": []}), encoding="utf-8")

    with pytest.raises(ValueError, match="No indices"):
        load_indices(path)


def test_load_indices_rejects_duplicate_entries(tmp_path) -> None:
    path = tmp_path / "duplicate.json"
    path.write_text(json.dumps({"count": 2, "indices": [1, 1]}), encoding="utf-8")

    with pytest.raises(ValueError, match="Duplicate indices"):
        load_indices(path)
