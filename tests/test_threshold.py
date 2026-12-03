"""Testes de B1 (limiar de NDVI/NBR) com dados sintéticos (CPU, offline)."""
import json

import numpy as np
import pytest
import yaml
import zarr

from terrafm_temporal.data.annual import N_FEAT, create_annual_store, write_annual_year
from terrafm_temporal.data.mapbiomas import write_labels
from terrafm_temporal.data.tokens import create_token_store, write_token_date
from terrafm_temporal.models.baselines import INDEX_CHANNEL, fit_threshold, train_threshold

S = 8
GRID = np.arange(-1.0, 1.0 + 1e-9, 0.005)
MODEL = {"name": "b1t", "kind": "threshold", "indices": ["ndvi", "nbr"],
         "grid": {"start": -1.0, "stop": 1.0, "step": 0.005}}
TRAIN = {"seed": 7}


def _day(s):
    return int((np.datetime64(s) - np.datetime64("1970-01-01")).astype(int))


def _make(tmp_path, splits, feats, zero_pixel=None):
    """Recortes sintéticos 8x8, anos 2024-2025; ``feats[rid] = (ndvi, nbr)`` em [S,S] (mesmo nos dois anos)."""
    for d in ("tokens", "annual", "labels"):
        (tmp_path / d).mkdir(exist_ok=True)
    days = np.array([_day("2024-03-10"), _day("2025-03-10")], np.int32)
    lines = ["recorte_id,row,col,x_min,y_max,split,block"]
    g = np.zeros((S, S), bool)
    g[:, : S // 2] = True  # metade esquerda = floresta
    for i, (rid, sp) in enumerate(splits.items()):
        lines.append(f"{rid},{i},0,0.0,0.0,{sp},{i}")
        store = create_token_store(tmp_path / "tokens" / f"{rid}.zarr", days, 2, 2)
        for t in range(len(days)):
            write_token_date(store, t, np.zeros((2, 2), np.float16), np.ones(2, bool), np.full(2, 70, np.int16))
        cls = np.where(g, 3, 1).astype(np.uint8)
        write_labels(tmp_path / "labels" / f"{rid}.zarr", [2024, 2025], np.stack([cls, cls]))
        a = create_annual_store(tmp_path / "annual" / f"{rid}.zarr", [2024, 2025], S)
        ndvi, nbr = feats[rid]
        for y in range(2):
            f = np.zeros((N_FEAT, S, S), np.float16)
            f[INDEX_CHANNEL["ndvi"]], f[INDEX_CHANNEL["nbr"]] = ndvi, nbr
            if zero_pixel is not None and rid == zero_pixel:
                f[:, 0, 0] = 0
            write_annual_year(a, y, f)
    (tmp_path / "recortes.csv").write_text("\n".join(lines) + "\n")
    p = {"splits": str(tmp_path / "recortes.csv"), "labels": str(tmp_path / "labels"),
         "runs": str(tmp_path / "runs"), "tokens": str(tmp_path / "tokens"), "annual": str(tmp_path / "annual"),
         "tokens_mini": str(tmp_path / "tokens_mini"), "annual_mini": str(tmp_path / "annual_mini")}
    return {"paths": p}


def _feats():
    g = np.zeros((S, S), bool)
    g[:, : S // 2] = True
    sep = np.where(g, 0.7, 0.2)
    noisy = sep.copy()
    noisy[:2] = np.where(g[:2], 0.2, 0.7)  # 25% dos pixels invertidos -> bal_acc 0,75
    const = np.full((S, S), 0.5)
    # r0 (train): NDVI perfeito, NBR ruidoso. r1 (val): NBR perfeito, NDVI constante.
    return {"r0": (sep, noisy), "r1": (const, sep)}


def test_fit_threshold_separable():
    values = np.array([0.2, 0.2, 0.7, 0.7])
    target = np.array([0, 0, 1, 1])
    t, acc = fit_threshold(values, target, GRID)
    assert acc == pytest.approx(1.0)
    assert 0.2 < t <= 0.7
    assert t == pytest.approx(0.205)  # empate: vale o menor limiar


def test_fit_threshold_ignores_nodata():
    values = np.array([0.2, 0.2, 0.7, 0.7])
    target = np.array([0, 0, 1, 1])
    base = fit_threshold(values, target, GRID)
    values2 = np.concatenate([values, [0.9, -0.5, 0.1]])
    target2 = np.concatenate([target, [-1, -1, -1]])
    assert fit_threshold(values2, target2, GRID) == base


def test_threshold_choice_uses_val_for_index(tmp_path):
    cfg = _make(tmp_path, {"r0": "train", "r1": "val"}, _feats())
    run = train_threshold(MODEL, cfg, TRAIN, "extrema")
    m = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    assert m["by_index"]["ndvi"]["train_bal_acc"] > m["by_index"]["nbr"]["train_bal_acc"]
    assert m["by_index"]["nbr"]["val_bal_acc"] > m["by_index"]["ndvi"]["val_bal_acc"]
    assert m["index"] == "nbr"


def test_threshold_fit_never_opens_test(tmp_path, monkeypatch):
    cfg = _make(tmp_path, {"r0": "train", "r1": "val", "r9": "test"}, {**_feats(), "r9": _feats()["r0"]})
    opened = []
    real = zarr.open_group

    def spy(path, *a, **k):
        opened.append(str(path))
        return real(path, *a, **k)

    monkeypatch.setattr(zarr, "open_group", spy)
    train_threshold(MODEL, cfg, TRAIN, "extrema")
    assert any("r0" in p for p in opened) and any("r1" in p for p in opened)
    assert not any("r9" in p for p in opened)


def test_train_threshold_writes_params(tmp_path):
    cfg = _make(tmp_path, {"r0": "train", "r1": "val"}, _feats(), zero_pixel="r0")
    run = train_threshold(MODEL, cfg, TRAIN, "extrema")
    params = json.loads((run / "params.json").read_text(encoding="utf-8"))
    assert set(params) == {"index", "channel", "threshold"}
    assert params["index"] == "nbr" and params["channel"] == INDEX_CHANNEL["nbr"]
    m = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    for k in ("index", "threshold", "train_bal_acc", "val_bal_acc", "val_f1_forest", "by_index", "smoke",
              "n_nodata_pairs"):
        assert k in m, k
    assert m["threshold"] == params["threshold"] and m["smoke"] is False
    assert m["val_bal_acc"] == pytest.approx(1.0)
    assert m["n_nodata_pairs"] == {"train": 2, "val": 0}  # o pixel (0,0) zerado nos 2 anos de r0
    conf = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
    assert conf["seed"] == 7 and conf["model"]["kind"] == "threshold" and "git_commit" in conf


def test_train_threshold_mini_uses_train_as_val(tmp_path):
    cfg = _make(tmp_path, {"r0": "train"}, _feats())
    # no mini os caminhos têm sufixo _mini
    for k in ("tokens", "annual"):
        (tmp_path / k).rename(tmp_path / f"{k}_mini")
    run = train_threshold(MODEL, cfg, TRAIN, "mini")
    m = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    assert m["smoke"] is True and m["val_bal_acc"] == pytest.approx(m["by_index"][m["index"]]["train_bal_acc"])
