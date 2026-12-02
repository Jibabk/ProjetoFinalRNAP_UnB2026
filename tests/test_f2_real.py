"""Testes de aceite da F2 sobre os tokens reais do mini-AOI (PLANO §4.1).

Rodam sobre ``data/tokens_mini/`` e ``data/cube_mini/``, gerados por ``scripts/04_extract_tokens.py --aoi mini``.
Se o armazém não existe, o teste falha (a extração do mini é parte do aceite), em vez de pular.
"""
from __future__ import annotations

import csv
import json

import numpy as np
import pytest
import torch
import torch.nn.functional as F
import zarr

from terrafm_temporal.data.dataset import TokenDataset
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


def _split_ids() -> dict[str, list[str]]:
    with open(repo_path(dcfg["paths"]["splits"]), newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    out: dict[str, list[str]] = {}
    for r in rows:
        out.setdefault(r["split"], []).append(r["recorte_id"])
    return out


def test_all_token_stores_complete():
    ids = sorted(i for v in _split_ids().values() for i in v)
    assert len(ids) == 73
    tok_dir, cube_dir = repo_path(dcfg["paths"]["tokens"]), repo_path(dcfg["paths"]["cube"])
    on_disk = sorted(p.stem for p in tok_dir.glob("*.zarr"))
    assert on_disk == ids
    for rid in ids:
        s = zarr.open_group(str(tok_dir / f"{rid}.zarr"), mode="r")
        c = zarr.open_group(str(cube_dir / f"{rid}.zarr"), mode="r")
        assert s["done"][:].all(), rid
        assert np.array_equal(s["date"][:], c["date"][:]), rid


def test_dataset_loads_every_split():
    for split, n in {"train": 46, "val": 15, "test": 12}.items():
        ds = TokenDataset(dcfg, split)
        assert len(ds) == n
        item = ds[0]
        t = item["tokens"].shape[0]
        assert item["tokens"].shape == (t, 196, 768)
        assert item["token_valid"].shape == (t, 196)
        assert item["token_doy"].shape == (t, 196)
        assert item["date"].shape == (t,)
        assert item["forest"].shape == (9, 224, 224)
        assert item["years"].shape == (9,)
        assert torch.isfinite(item["tokens"].float()).all()


def test_probe_run_passed():
    pcfg = load_config("configs/probe.yaml")
    runs = sorted(repo_path(dcfg["paths"]["runs"]).glob(f"*_{pcfg['run_name']}"))
    assert runs, "no sanity_probe run: run scripts/05_sanity_probe.py"
    m = json.loads((runs[-1] / "metrics.json").read_text())
    assert m["passed"] is True
    assert m["bal_acc_val"] >= pcfg["min_bal_acc"]
