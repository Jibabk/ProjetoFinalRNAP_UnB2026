"""Testes de aceite da F4 sobre dados reais: amostras por pixel de B2 e passagem direta de P-LTAE e B2.

Rodam sobre ``data/pixel_samples/`` e ``data/annual/`` (Extrema). Se um armazém falta, o teste falha.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from terrafm_temporal.data.dataset import TokenDataset
from terrafm_temporal.models.baselines import TempCNN
from terrafm_temporal.models.model import build_model
from terrafm_temporal.utils import load_config, repo_path

pytestmark = pytest.mark.weights

dcfg = load_config("configs/data.yaml")


def _samples(split):
    return np.load(repo_path(dcfg["paths"]["pixel_samples"]) / f"{split}.npz")


def test_pixel_samples_complete():
    for split in ("train", "val"):
        d = _samples(split)
        p = d["x"].shape[0]
        assert d["x"].shape == (p, 9, 23, 14), split
        assert d["y"].shape == (p, 9), split
        assert p > 0
        assert np.isfinite(d["x"].astype(np.float32)).all(), split
        assert set(np.unique(d["y"])) <= {-1, 0, 1}, split
        ids = set(np.unique(d["recorte_id"]).tolist())
        assert ids == set(TokenDataset(dcfg, split, aoi="extrema").ids), split  # só recortes do próprio split


def test_model_forward_real_item():
    ds = TokenDataset(dcfg, "train", aoi="extrema", annual=True)
    batch = next(iter(DataLoader(ds, batch_size=1, shuffle=False)))
    model = build_model(load_config("configs/model/p_ltae.yaml")).eval()  # cabeça sem treino
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(dev)
    batch = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in batch.items()}
    with torch.no_grad():
        logits = model(batch)
    assert logits.shape == (1, 9, 224, 224)
    assert torch.isfinite(logits).all()


def test_tempcnn_forward_real_pixels():
    d = _samples("train")
    x = torch.from_numpy(d["x"][:, 0].astype(np.float32))  # [P,23,14]: um ano por pixel
    y = d["y"][:, 0]
    pairs = x[torch.from_numpy(y != -1)][:1024]
    assert pairs.shape == (1024, 23, 14)
    model = TempCNN().eval()
    with torch.no_grad():
        logits = model(pairs)
    assert logits.shape == (1024,)
    assert torch.isfinite(logits).all()
