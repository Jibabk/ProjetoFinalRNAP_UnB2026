"""Testes do TokenDataset com armazéns, rótulos e divisão sintéticos (offline)."""
import numpy as np
import pytest
import torch

from terrafm_temporal.data.annual import N_FEAT, create_annual_store, write_annual_year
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
        days = np.array([19800, 20000, 20150], dtype=np.int32)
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
    assert item["date"].tolist() == [19800, 20000, 20150]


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


def _make_mini(tmp_path, days, years, with_annual=None):
    """Cfg com tokens_mini/annual_mini; só 'm1' (train) tem tokens, 'm2' não. ``with_annual``: nº de anos done."""
    mini = tmp_path / "mini"
    mini.mkdir()
    paths = {k: mini / k for k in ("tokens", "labels", "annual")}
    for p in paths.values():
        p.mkdir()
    (mini / "recortes.csv").write_text("recorte_id,row,col,x_min,y_max,split,block\n"
                                       "m1,0,0,0.0,0.0,train,0\nm2,1,0,0.0,0.0,train,1\n")
    days = np.asarray(days, np.int32)
    store = create_token_store(paths["tokens"] / "m1.zarr", days, N, D)
    for t in range(len(days)):
        write_token_date(store, t, np.zeros((N, D), np.float16), np.ones(N, bool), np.full(N, 100, np.int16))
    cls = np.full((3, S, S), 3, np.uint8)
    write_labels(paths["labels"] / "m1.zarr", [2017, 2018, 2024], cls)
    write_labels(paths["labels"] / "m2.zarr", [2017, 2018, 2024], cls)
    if with_annual is not None:
        a = create_annual_store(paths["annual"] / "m1.zarr", years, S)
        for y in range(with_annual):
            write_annual_year(a, y, np.full((N_FEAT, S, S), y + 1, np.float16))
    return {"paths": {"splits": str(mini / "recortes.csv"), "tokens": "x", "labels": str(paths["labels"]),
                      "tokens_mini": str(paths["tokens"]), "annual_mini": str(paths["annual"])}}


def _day(y):
    return int((np.datetime64(f"{y}-06-01") - np.datetime64("1970-01-01")).astype(int))


def test_dataset_mini_years_follow_dates(tmp_path):
    cfg = _make_mini(tmp_path, [_day(2024)], [2024])
    ds = TokenDataset(cfg, "train", aoi="mini")
    assert len(ds) == 1  # m2 não tem tokens no mini
    item = ds[0]
    assert item["years"].tolist() == [2024] and tuple(item["forest"].shape) == (1, S, S)


def test_dataset_year_idx(tmp_path):
    cfg = _make_mini(tmp_path, [_day(2017), _day(2018)], [2017, 2018])
    item = TokenDataset(cfg, "train", aoi="mini")[0]
    assert item["years"].tolist() == [2017, 2018]
    assert item["year_idx"].tolist() == [0, 1] and item["year_idx"].dtype == torch.int64


def test_dataset_annual_item(tmp_path):
    cfg = _make_mini(tmp_path, [_day(2017), _day(2018)], [2017, 2018], with_annual=2)
    item = TokenDataset(cfg, "train", aoi="mini", annual=True)[0]
    assert item["annual"].dtype == torch.float16 and tuple(item["annual"].shape) == (2, N_FEAT, S, S)
    assert item["annual"][1, 0, 0, 0] == 2


def test_dataset_rejects_incomplete_annual(tmp_path):
    cfg = _make_mini(tmp_path, [_day(2017), _day(2018)], [2017, 2018], with_annual=1)
    with pytest.raises(RuntimeError, match="m1"):
        TokenDataset(cfg, "train", aoi="mini", annual=True)


def test_dataset_rejects_unknown_split(tmp_path):
    with pytest.raises(ValueError):
        TokenDataset(_make(tmp_path, {"r1": "train"}), "holdout")
