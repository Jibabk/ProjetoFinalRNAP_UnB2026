"""Testes de aceite da F5 sobre dados reais (rodadas e tokens da RTX 5050)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
import zarr
from torch.utils.data import DataLoader

from terrafm_temporal.data.dataset import TokenDataset
from terrafm_temporal.models.model import build_model
from terrafm_temporal.utils import load_config, repo_path

pytestmark = pytest.mark.weights

dcfg = load_config("configs/data.yaml")
F3_P_RUN = "outputs/runs/20261204-1612_p_mamba"


def test_f3_checkpoint_reproduces_pred():
    """P da F3 (sem as chaves de A1/A3) carrega com strict=True e reproduz o `yhat` gravado."""
    run = repo_path(F3_P_RUN)
    cfg = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
    assert "date_mode" not in cfg["model"] and "mask_mode" not in cfg["model"]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg["model"]).to(dev)
    model.load_state_dict(torch.load(run / "model.pth", map_location=dev), strict=True)
    model.eval()
    ds = TokenDataset(dcfg, "val", aoi=cfg["aoi"], annual=True)
    item = next(iter(DataLoader(ds, batch_size=1, shuffle=False)))
    rid = item["recorte_id"][0]
    batch = {k: (v.to(dev) if isinstance(v, torch.Tensor) else v) for k, v in item.items()}
    with torch.no_grad():
        yhat = (model(batch)[0] > 0).cpu().numpy()  # fp32, em memória
    saved = zarr.open_group(str(run / "pred_val" / f"{rid}.zarr"), mode="r")["yhat"][:]
    assert yhat.shape == saved.shape
    ndiff = int((yhat != saved).sum())
    assert ndiff == 0, f"{ndiff} of {saved.size} pixel-years differ for {rid}"


def test_units_union_matches_dissolved_app():
    """A união das unidades de APP coincide (< 1 %) com `app.gpkg` recortado às Posses."""
    import geopandas as gpd

    vec = repo_path(dcfg["paths"]["vector"])
    units = gpd.read_file(repo_path(dcfg["app"]["units_file"]))
    app = gpd.read_file(vec / "app.gpkg")
    posses = gpd.read_file(vec / "posses.gpkg")
    union_area = units.geometry.union_all().area
    ref_area = app.geometry.union_all().intersection(posses.geometry.union_all()).area
    rel = abs(union_area - ref_area) / ref_area
    assert rel < 0.01, f"union {union_area / 1e4:.2f} ha vs dissolved {ref_area / 1e4:.2f} ha (rel diff {rel:.4%})"


@pytest.mark.parametrize("name", ["p_mamba_a1_nominal", "p_mamba_a1_nodate", "p_mamba_a3_keep"])
def test_variants_forward_real_item(name):
    """Cada variante da F5 devolve logits [1, 9, 224, 224] finitos sobre o 1o item de treino de Extrema."""
    mcfg = load_config(f"configs/model/{name}.yaml")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(mcfg).to(dev).eval()
    ds = TokenDataset(dcfg, "train", aoi="extrema", annual=True)
    item = next(iter(DataLoader(ds, batch_size=1, shuffle=False)))
    batch = {k: (v.to(dev) if isinstance(v, torch.Tensor) else v) for k, v in item.items()}
    with torch.no_grad():
        logits = model(batch)
    assert tuple(logits.shape) == (1, 9, 224, 224)
    assert bool(torch.isfinite(logits).all())
