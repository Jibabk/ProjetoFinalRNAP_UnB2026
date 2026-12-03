"""Testes do laço de treino com dados sintéticos (CPU, offline)."""
import csv as csvmod
import json

import numpy as np
import pytest
import torch
import yaml
import zarr
from torch.utils.data import DataLoader

import terrafm_temporal.train as train_mod
from terrafm_temporal.data.annual import N_FEAT, create_annual_store, write_annual_year
from terrafm_temporal.data.dataset import TokenDataset
from terrafm_temporal.data.mapbiomas import write_labels
from terrafm_temporal.data.tokens import create_token_store, write_token_date
from terrafm_temporal.evaluate import pixel_metrics
from terrafm_temporal.train import compute_pos_weight, evaluate_split, train

# O decodificador é fixo em 224x224 e os tokens em 196x768, então o sintético usa essas formas
# (com d e canais ocultos pequenos para ficar rápido na CPU).
S, N, D = 224, 196, 768
PATTERNS = [[[1, -1], [-1, 1]], [[1, 1], [-1, -1]], [[1, -1], [1, -1]], [[-1, 1], [1, 1]]]


def _day(s):
    return int((np.datetime64(s) - np.datetime64("1970-01-01")).astype(int))


def _make(tmp_path, splits, mini=False):
    """Cria recortes sintéticos; rótulo = sinal do canal 0 do token (blocos de 7x7 tokens)."""
    sfx = "_mini" if mini else ""
    paths = {k: tmp_path / (k + sfx) for k in ("tokens", "annual")}
    paths["labels"] = tmp_path / "labels"
    for p in paths.values():
        p.mkdir(exist_ok=True)
    lines = ["recorte_id,row,col,x_min,y_max,split,block"]
    days = np.array([_day("2024-03-10"), _day("2024-09-10"), _day("2025-03-10"), _day("2025-09-10")], np.int32)
    rng = np.random.default_rng(0)
    for i, (rid, sp) in enumerate(splits.items()):
        lines.append(f"{rid},{i},0,0.0,0.0,{sp},{i}")
        g = np.kron(np.array(PATTERNS[i % len(PATTERNS)]), np.ones((7, 7)))
        tok = rng.normal(0, 0.1, (N, D)).astype(np.float16)
        tok[:, 0] = 3 * g.reshape(-1)
        store = create_token_store(paths["tokens"] / f"{rid}.zarr", days, N, D)
        for t in range(len(days)):
            write_token_date(store, t, tok, np.ones(N, bool), np.full(N, 100 + t, np.int16))
        pix = np.kron(g, np.ones((16, 16))) > 0
        cls = np.where(pix, 3, 1).astype(np.uint8)
        write_labels(paths["labels"] / f"{rid}.zarr", [2024, 2025], np.stack([cls, cls]))
        a = create_annual_store(paths["annual"] / f"{rid}.zarr", [2024, 2025], S)
        for y in range(2):
            write_annual_year(a, y, np.zeros((N_FEAT, S, S), np.float16))
    (tmp_path / "recortes.csv").write_text("\n".join(lines) + "\n")
    p = {"splits": str(tmp_path / "recortes.csv"), "labels": str(paths["labels"]),
         "runs": str(tmp_path / "runs"), "tokens": str(tmp_path / "tokens"), "annual": str(tmp_path / "annual"),
         "tokens_mini": str(tmp_path / "tokens_mini"), "annual_mini": str(tmp_path / "annual_mini")}
    return {"paths": p}


MODEL_B3 = {"name": "b3t", "head": "mean", "d": 8, "decoder": {"hidden": 4, "n_layers": 1}}
MODEL_P = {"name": "pt", "head": "mamba", "d": 8, "d_state": 4, "n_heads": 2, "kernel": 3,
           "decoder": {"hidden": 4, "n_layers": 1}}
TRAIN = {"seed": 7, "epochs": 3, "patience": 50, "batch_size": 1, "lr": 0.01, "weight_decay": 0.0,
         "num_workers": 0, "device": "cpu"}


def _rows(run):
    with open(run / "train_log.csv", encoding="utf-8", newline="") as f:
        return list(csvmod.DictReader(f))


def test_pos_weight_ignores_nodata(tmp_path):
    cfg = _make(tmp_path, {"r0": "train"})
    cls = np.zeros(2 * S * S, np.uint8)  # 0 = sem rótulo (-1)
    cls[:30] = 1  # outra classe -> 0
    cls[30:40] = 3  # floresta -> 1
    write_labels(tmp_path / "labels" / "r0.zarr", [2024, 2025], cls.reshape(2, S, S))
    assert compute_pos_weight(TokenDataset(cfg, "train", annual=True)) == pytest.approx(3.0)


def test_pos_weight_does_not_load_tokens(tmp_path, monkeypatch):
    cfg = _make(tmp_path, {"r0": "train"})
    ds = TokenDataset(cfg, "train")

    def boom(*a, **k):
        raise AssertionError("tokens loaded")

    monkeypatch.setattr(TokenDataset, "__getitem__", boom)
    assert compute_pos_weight(ds) > 0


def test_pixel_metrics_basic():
    pred = torch.tensor([1, 1, 0, 0, 1])
    target = torch.tensor([1, 0, 0, -1, -1])
    m = pixel_metrics(pred, target)
    assert m["n"] == 3
    assert m["bal_acc"] == pytest.approx(0.75)
    assert m["f1_forest"] == pytest.approx(2 * 0.5 * 1 / 1.5)


def test_train_never_opens_test(tmp_path, monkeypatch):
    cfg = _make(tmp_path, {"r0": "train", "r1": "val", "r9": "test"})
    opened = []
    real = zarr.open_group

    def spy(path, *a, **k):
        opened.append(str(path))
        return real(path, *a, **k)

    monkeypatch.setattr(zarr, "open_group", spy)
    train(MODEL_B3, cfg, {**TRAIN, "epochs": 1}, "extrema")
    assert any("r0" in p for p in opened) and any("r1" in p for p in opened)
    assert not any("r9" in p for p in opened)


def test_train_writes_run_files(tmp_path):
    cfg = _make(tmp_path, {"r0": "train"}, mini=True)
    run = train(MODEL_P, cfg, {**TRAIN, "epochs": 2}, "mini")
    conf = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
    assert conf["seed"] == 7 and conf["git_commit"] and conf["aoi"] == "mini"
    assert conf["model"]["head"] == "mamba" and conf["train"]["epochs"] == 2
    m = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    for k in ("best_epoch", "val_bal_acc", "val_f1_forest", "val_loss", "pos_weight", "n_train", "n_val",
              "epoch_s_mean", "smoke"):
        assert k in m, k
    assert m["smoke"] is True and m["n_train"] == 1 and m["n_val"] == 1
    rows = _rows(run)
    assert list(rows[0]) == ["epoch", "train_loss", "val_loss", "val_bal_acc", "val_f1_forest", "s"]
    assert len(rows) == 2
    assert (run / "model.pth").exists()


def test_train_smoke_false_for_extrema(tmp_path):
    cfg = _make(tmp_path, {"r0": "train", "r1": "val"})
    run = train(MODEL_B3, cfg, {**TRAIN, "epochs": 1}, "extrema")
    assert json.loads((run / "metrics.json").read_text(encoding="utf-8"))["smoke"] is False


def test_train_overfits_tiny_problem(tmp_path):
    cfg = _make(tmp_path, {"r0": "train", "r1": "train", "r2": "val"})
    run = train(MODEL_B3, cfg, {**TRAIN, "epochs": 30}, "extrema")
    m = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    assert m["val_bal_acc"] > 0.9


def test_train_selects_best_val_epoch(tmp_path):
    cfg = _make(tmp_path, {"r0": "train", "r1": "val"})
    run = train(MODEL_B3, cfg, {**TRAIN, "epochs": 6}, "extrema")
    accs = [float(r["val_bal_acc"]) for r in _rows(run)]
    m = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    assert m["best_epoch"] == int(np.argmax(accs)) + 1
    assert m["val_bal_acc"] == pytest.approx(max(accs))


def test_train_early_stops(tmp_path):
    cfg = _make(tmp_path, {"r0": "train", "r1": "val"})
    run = train(MODEL_B3, cfg, {**TRAIN, "epochs": 30, "patience": 1, "lr": 0.0}, "extrema")
    assert len(_rows(run)) == 2  # lr=0: sem melhora após a época 1


def test_train_raises_on_nonfinite_loss(tmp_path, monkeypatch):
    cfg = _make(tmp_path, {"r0": "train", "r1": "val"})
    monkeypatch.setattr(train_mod, "masked_bce", lambda logits, t, pw: logits.sum() * float("nan"))
    with pytest.raises(RuntimeError, match="non-finite loss at epoch 1"):
        train(MODEL_B3, cfg, {**TRAIN, "epochs": 2}, "extrema")


def test_evaluate_split_raises_on_non_finite_logits(tmp_path):
    class NanModel(torch.nn.Module):
        def forward(self, batch):
            out = torch.zeros_like(batch["forest"], dtype=torch.float32)
            out[0, 0, 0] = float("nan")
            return out

    cfg = _make(tmp_path, {"r0": "train"})
    ds = TokenDataset(cfg, "train", annual=True)
    with pytest.raises(RuntimeError, match="non-finite logits in validation"):
        evaluate_split(NanModel(), DataLoader(ds, batch_size=1), torch.device("cpu"))


def test_evaluate_split_returns_metrics(tmp_path):
    from terrafm_temporal.models.model import build_model

    cfg = _make(tmp_path, {"r0": "train"})
    ds = TokenDataset(cfg, "train", annual=True)
    out = evaluate_split(build_model(MODEL_B3), DataLoader(ds, batch_size=1), torch.device("cpu"))
    assert set(out) >= {"bal_acc", "f1_forest", "loss"}
