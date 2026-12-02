"""Testes de aceite da F2 sobre os tokens reais do mini-AOI (PLANO §4.1).

Rodam sobre ``data/tokens_mini/`` e ``data/cube_mini/``, gerados por ``scripts/04_extract_tokens.py --aoi mini``.
Se o armazém não existe, o teste falha (a extração do mini é parte do aceite), em vez de pular.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn.functional as F
import zarr

from terrafm_temporal.utils import load_config, repo_path

pytestmark = pytest.mark.weights

dcfg = load_config("configs/data.yaml")
RID = "r050c045"


def _open(key: str):
    path = repo_path(dcfg["paths"][key]) / f"{RID}.zarr"
    assert path.exists(), f"{path} missing: run scripts/04_extract_tokens.py --aoi mini"
    return zarr.open_group(str(path), mode="r")


def test_mini_tokens_finite():
    g = _open("tokens_mini")
    assert g["done"][:].all()
    tok = g["tokens"][:].astype(np.float32)
    assert np.isfinite(tok).all()
    assert tok.std() > 0


def test_mini_tokens_match_encoder(real_encoder):
    store, cube = _open("tokens_mini"), _open("cube_mini")
    x = torch.from_numpy(cube["x"][0].astype(np.float32))[None]
    with torch.no_grad():
        ref = real_encoder(x)[0]  # fp32 em CPU
    got = torch.from_numpy(store["tokens"][0].astype(np.float32))
    assert got.shape == ref.shape
    assert F.cosine_similarity(got, ref, dim=-1).mean() >= 0.99
