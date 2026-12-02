"""Testes do TokenDataset com armazéns, rótulos e divisão sintéticos (offline)."""
import numpy as np
import pytest
import torch

from terrafm_temporal.data.dataset import TokenDataset
from terrafm_temporal.data.mapbiomas import write_labels
from terrafm_temporal.data.tokens import create_token_store, write_token_date

T, N, D, Y, S = 3, 196, 768, 2, 224


def _make(tmp_path, splits, incomplete=None):
    """Cria CSV, armazéns e rótulos para ``splits`` ({id: split}); devolve o data_cfg."""
    paths = {k: tmp_path / k for k in ("tokens", "labels")}
    paths["tokens"].mkdir()
    paths["labels"].mkdir()
    csv = tmp_path / "recortes.csv"
    lines = ["recorte_id,row,col,x_min,y_max,split,block"]
    for i, (rid, sp) in enumerate(splits.items()):
        lines.append(f"{rid},{i},0,0.0,0.0,{sp},{i}")
        days = np.array([17000, 17016, 17032], dtype=np.int32)
        store = create_token_store(paths["tokens"] / f"{rid}.zarr", days, N, D)
        for t in range(T):
            if rid == incomplete and t == 1:
                continue
            write_token_date(store, t, np.full((N, D), i, np.float16), np.ones(N, bool),
                             np.full(N, 100 + t, np.int16))
        cls = np.zeros((Y, S, S), np.uint8)
        cls[0, :10] = 3
        cls[0, 10:20] = 9
        cls[1] = 3
        write_labels(paths["labels"] / f"{rid}.zarr", [2024, 2025], cls)
    csv.write_text("\n".join(lines) + "\n")
    return {"paths": {"splits": str(csv), "tokens": str(paths["tokens"]), "labels": str(paths["labels"])}}


def test_dataset_lists_only_its_split(tmp_path):
    cfg = _make(tmp_path, {"r1": "train", "r2": "val", "r0": "train", "r3": "train"})
    tr, va = TokenDataset(cfg, "train"), TokenDataset(cfg, "val")
    assert (len(tr), len(va)) == (3, 1)
    ids = [tr[i]["recorte_id"] for i in range(len(tr))]
    assert ids == ["r0", "r1", "r3"]  # ordem de recorte_id
    assert va[0]["recorte_id"] == "r2" and "r2" not in ids


def test_dataset_item_shapes_and_dtypes(tmp_path):
    item = TokenDataset(_make(tmp_path, {"r1": "train"}), "train")[0]
    exp = {"tokens": ((T, N, D), torch.float16), "token_valid": ((T, N), torch.bool),
           "token_doy": ((T, N), torch.int16), "date": ((T,), torch.int32),
           "forest": ((Y, S, S), torch.int8), "years": ((Y,), torch.int16)}
    for k, (shape, dt) in exp.items():
        assert isinstance(item[k], torch.Tensor) and tuple(item[k].shape) == shape and item[k].dtype == dt, k
    assert item["years"].tolist() == [2024, 2025]
    assert item["date"].tolist() == [17000, 17016, 17032]


def test_dataset_forest_target_from_labels(tmp_path):
    f = TokenDataset(_make(tmp_path, {"r1": "train"}), "train")[0]["forest"]
    assert f[0, 0, 0] == 1  # classe 3
    assert f[0, 15, 0] == 0  # classe 9 (silvicultura)
    assert f[0, 100, 0] == -1  # classe 0
    assert (f[1] == 1).all()


def test_dataset_rejects_incomplete_store(tmp_path):
    cfg = _make(tmp_path, {"r1": "train", "r2": "train"}, incomplete="r2")
    with pytest.raises(RuntimeError, match="r2"):
        TokenDataset(cfg, "train")


def test_dataset_rejects_missing_store(tmp_path):
    cfg = _make(tmp_path, {"r1": "train"})
    cfg2 = dict(cfg, paths=dict(cfg["paths"], tokens=str(tmp_path / "nada")))
    with pytest.raises(RuntimeError, match="r1"):
        TokenDataset(cfg2, "train")


def test_dataset_rejects_unknown_split(tmp_path):
    with pytest.raises(ValueError):
        TokenDataset(_make(tmp_path, {"r1": "train"}), "holdout")
