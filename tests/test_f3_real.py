"""Testes de aceite da F3 sobre dados reais: atributos anuais e passagem direta dos modelos P e B3.

Rodam sobre ``data/annual/`` (Extrema) e ``data/annual_mini/``. Se um armazém falta, o teste falha.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch
import zarr
from torch.utils.data import DataLoader

from terrafm_temporal.data.dataset import TokenDataset
from terrafm_temporal.models.model import build_model
from terrafm_temporal.utils import load_config, repo_path

pytestmark = pytest.mark.weights

dcfg = load_config("configs/data.yaml")
YEARS = list(range(2017, 2026))


def test_annual_stores_complete():
    stores = sorted(repo_path(dcfg["paths"]["annual"]).glob("*.zarr"))
    assert len(stores) == 73
    for p in stores:
        g = zarr.open_group(str(p), mode="r")
        assert g["year"][:].tolist() == YEARS, p.name
        assert g["done"][:].all(), p.name
        assert np.isfinite(g["feat"][:].astype(np.float32)).all(), p.name


def test_annual_values_plausible():
    stores = sorted(repo_path(dcfg["paths"]["annual_mini"]).glob("*.zarr"))
    assert stores, "annual_mini is empty"
    for p in stores:
        feat = zarr.open_group(str(p), mode="r")["feat"][:].astype(np.float32)
        assert feat[:, :12].min() >= 0 and feat[:, :12].max() <= 1.1, p.name  # refletância
        assert feat[:, 12:].min() >= -1 and feat[:, 12:].max() <= 1, p.name  # NDVI e NBR


@pytest.mark.parametrize("cfg_path", ["configs/model/p_mamba.yaml", "configs/model/b3.yaml"])
def test_model_forward_real_item(cfg_path):
    ds = TokenDataset(dcfg, "train", aoi="extrema", annual=True)
    batch = next(iter(DataLoader(ds, batch_size=1, shuffle=False)))
    model = build_model(load_config(cfg_path)).eval()  # CPU: não disputa a GPU com outros testes
    with torch.no_grad():
        logits = model(batch)
    assert logits.shape == (1, 9, 224, 224)
    assert torch.isfinite(logits).all()
