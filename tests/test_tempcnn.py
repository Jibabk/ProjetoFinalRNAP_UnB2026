"""Testes da TempCNN (B2) e do treino por pixel, com .npz sintéticos (CPU, offline)."""
import csv as csvmod
import json

import numpy as np
import pytest
import torch
import yaml
from torch import nn

import terrafm_temporal.train as train_mod
from terrafm_temporal.models.baselines import TempCNN
from terrafm_temporal.train import LOG_COLUMNS, train_pixel

MODEL = {"name": "b2t", "kind": "pixel", "hidden": 8, "kernel": 5, "fc": 16, "dropout": 0.1,
         "batch_pairs": 64, "predict_chunk": 100}
TRAIN = {"seed": 5, "epochs": 30, "patience": 50, "batch_size": 1, "lr": 0.01, "weight_decay": 0.0,
         "num_workers": 0, "device": "cpu"}


def _samples(n, y_years=2, seed=0, nodata_frac=0.0):
    """Canal 12 = base por (pixel, ano) + ruído; rótulo = média do canal 12 > 0,5."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 0.2, (n, y_years, 23, 14)).astype(np.float32)
    base = rng.uniform(0, 1, (n, y_years, 1))
    x[..., 12] = base + rng.normal(0, 0.05, (n, y_years, 23))
    y = (x[..., 12].mean(-1) > 0.5).astype(np.int8)
    if nodata_frac:
        y[rng.random(y.shape) < nodata_frac] = -1
    return {"x": x.astype(np.float16), "y": y, "recorte_id": np.array(["r"] * n),
            "row": np.zeros(n, np.int16), "col": np.zeros(n, np.int16),
            "years": np.arange(2024, 2024 + y_years, dtype=np.int16)}


def _cfg(tmp_path, train, val, mini=True):
    key = "pixel_samples_mini" if mini else "pixel_samples"
    d = tmp_path / key
    d.mkdir()
    np.savez(d / "train.npz", **train)
    np.savez(d / "val.npz", **val)
    return {"paths": {key: str(d), "runs": str(tmp_path / "runs")}}


def test_tempcnn_output_shape():
    m = TempCNN()
    assert m(torch.randn(32, 23, 14)).shape == (32,)


def test_tempcnn_layers_match_spec():
    m = TempCNN()
    convs = [l for l in m.modules() if isinstance(l, nn.Conv1d)]
    assert len(convs) == 3
    assert convs[0].in_channels == 14
    assert all(c.out_channels == 64 and c.kernel_size == (5,) and c.padding == (2,) for c in convs)
    lins = [l for l in m.modules() if isinstance(l, nn.Linear)]
    assert [(l.in_features, l.out_features) for l in lins] == [(64 * 23, 256), (256, 1)]
    assert {l.p for l in m.modules() if isinstance(l, nn.Dropout)} == {0.5}
    assert sum(isinstance(l, nn.Dropout) for l in m.modules()) == 4


def test_train_pixel_writes_run_files(tmp_path):
    cfg = _cfg(tmp_path, _samples(80, seed=1), _samples(40, seed=2))
    run = train_pixel(MODEL, cfg, {**TRAIN, "epochs": 2}, "mini")
    conf = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
    assert conf["model"]["kind"] == "pixel" and conf["seed"] == 5 and len(conf["git_commit"]) == 40
    assert "git_dirty" in conf and conf["aoi"] == "mini"
    m = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    for k in ("best_epoch", "val_bal_acc", "val_f1_forest", "val_loss", "pos_weight", "n_train_pairs",
              "n_val_pairs", "epochs_run", "epoch_s_mean", "smoke"):
        assert k in m
    assert m["smoke"] is True and m["epochs_run"] == 2 and m["n_train_pairs"] == 160
    with open(run / "train_log.csv", encoding="utf-8", newline="") as f:
        rows = list(csvmod.DictReader(f))
    assert list(rows[0].keys()) == LOG_COLUMNS and len(rows) == 2
    state = torch.load(run / "model.pth", map_location="cpu")
    assert all(v.dtype == torch.float32 for v in state.values() if v.is_floating_point())


def test_train_pixel_ignores_nodata_pairs(tmp_path):
    tr = _samples(20, seed=3)
    tr["y"] = np.array([[1, -1]] * 5 + [[0, -1]] * 10 + [[-1, -1]] * 5, np.int8)  # 5 pares 1, 10 pares 0
    cfg = _cfg(tmp_path, tr, _samples(10, seed=4))
    run = train_pixel(MODEL, cfg, {**TRAIN, "epochs": 1}, "mini")
    m = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    assert m["n_train_pairs"] == 15
    assert m["pos_weight"] == pytest.approx(2.0)


def test_train_pixel_overfits_tiny_problem(tmp_path):
    cfg = _cfg(tmp_path, _samples(200, seed=6), _samples(100, seed=7))
    run = train_pixel(MODEL, cfg, TRAIN, "mini")
    m = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    assert m["val_bal_acc"] > 0.9


def test_train_pixel_raises_on_nonfinite_loss(tmp_path, monkeypatch):
    class Bad(nn.Module):
        def __init__(self, **kw):
            super().__init__()
            self.w = nn.Parameter(torch.zeros(1))

        def forward(self, x):
            return self.w.expand(x.shape[0]) * float("nan")

    monkeypatch.setattr(train_mod, "TempCNN", Bad)
    cfg = _cfg(tmp_path, _samples(20, seed=8), _samples(10, seed=9))
    with pytest.raises(RuntimeError, match="non-finite loss at epoch 1"):
        train_pixel(MODEL, cfg, TRAIN, "mini")
