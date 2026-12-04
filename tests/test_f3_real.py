"""Testes de aceite da F3 sobre dados reais: atributos anuais e passagem direta dos modelos P e B3.

Rodam sobre ``data/annual/`` (Extrema) e ``data/annual_mini/``. Se um armazém falta, o teste falha.
"""
from __future__ import annotations

import json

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


def _latest_full_run(suffix):
    """Rodada mais recente de ``*_<suffix>`` que não é de fumaça (lê ``metrics.json``)."""
    runs_dir = repo_path(dcfg["paths"]["runs"])
    for d in sorted(runs_dir.glob(f"*_{suffix}"), reverse=True):
        mfile = d / "metrics.json"
        if mfile.exists() and not json.loads(mfile.read_text(encoding="utf-8")).get("smoke", False):
            return d
    raise AssertionError(f"no non-smoke run for *_{suffix}")


def test_runs_have_required_files():
    for suffix in ("p_mamba", "b3"):
        d = _latest_full_run(suffix)
        for name in ("config.yaml", "metrics.json", "train_log.csv", "model.pth", "eval_test.json"):
            assert (d / name).exists(), f"{d.name}/{name}"


@pytest.mark.parametrize("split,table_name", [("test", "f3_p_vs_b3"), ("val", "f3_p_vs_b3_val")])
def test_table_matches_eval_files(split, table_name):
    rows = {}
    table = repo_path(dcfg["paths"]["tables"]) / f"{table_name}.md"
    for line in table.read_text(encoding="utf-8").splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        # 5 colunas na tabela original da F3; as versões seguintes acrescentam ref_* e maquina depois de n
        if len(cells) >= 5 and cells[0] in ("p_mamba", "b3"):
            rows[cells[0]] = cells
    assert set(rows) == {"p_mamba", "b3"}
    for suffix in ("p_mamba", "b3"):
        d = _latest_full_run(suffix)
        pix = json.loads((d / f"eval_{split}.json").read_text(encoding="utf-8"))["pixel"]["all"]
        _, run, bal, f1, n = rows[suffix][:5]
        assert run == d.name
        assert bal == f"{pix['bal_acc']:.4f}"
        assert f1 == f"{pix['f1_forest']:.4f}"
        assert int(n) == pix["n"]
