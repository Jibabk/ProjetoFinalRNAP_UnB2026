"""Testes de aceite da F4 sobre dados reais: amostras por pixel de B2 e passagem direta de P-LTAE e B2.

Rodam sobre ``data/pixel_samples/`` e ``data/annual/`` (Extrema). Se um armazém falta, o teste falha.
"""
from __future__ import annotations

import json

import numpy as np
import pytest
import torch
import yaml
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


# --- Aceites da avaliação da F4: arquivos das rodadas e tabela ---------------------------------------------

F4_PATTERNS = {
    "p_ltae": ("*_p_ltae", ["model.pth"]),
    "b2": ("*_b2", ["model.pth"]),
    "b1": ("*_b1", ["params.json"]),
    "ref": ("*_ref_mapbiomas", []),
}


def _latest_full_run(pattern: str):
    """Rodada mais recente do padrão cujo ``config.yaml`` tem ``aoi: extrema`` (descarta as de fumaça no mini)."""
    runs = []
    for d in sorted(repo_path("outputs/runs").glob(pattern)):
        cfg = yaml.safe_load((d / "config.yaml").read_text(encoding="utf-8"))
        if cfg.get("aoi") == "extrema":
            runs.append(d)
    assert runs, f"no full-AOI run for {pattern}"
    return runs[-1]  # o nome começa por AAAAMMDD-HHMM, então a ordem alfabética é a cronológica


def test_f4_runs_have_required_files():
    for key, (pattern, extra) in F4_PATTERNS.items():
        d = _latest_full_run(pattern)
        for name in ["config.yaml", "metrics.json", "eval_test.json", *extra]:
            assert (d / name).exists(), f"{key}: {d.name} lacks {name}"
        cfg = yaml.safe_load((d / "config.yaml").read_text(encoding="utf-8"))
        assert cfg["seed"] == 2026 and cfg["git_dirty"] is False, key


def test_f4_table_matches_eval_files():
    lines = (repo_path(dcfg["paths"]["tables"]) / "f4_test.md").read_text(encoding="utf-8").splitlines()
    rows = {}
    for ln in lines:
        if ln.startswith("|") and not ln.startswith("|---") and not ln.startswith("| modelo"):
            cells = [c.strip() for c in ln.strip("|").split("|")]
            rows[cells[1]] = cells
    for key, (pattern, _) in F4_PATTERNS.items():
        d = _latest_full_run(pattern)
        assert d.name in rows, f"{d.name} not in f4_test.md"
        cells = rows[d.name]
        res = json.loads((d / "eval_test.json").read_text(encoding="utf-8"))
        m = res["pixel"]["all"]
        if key == "ref":  # colunas por pixel são "—" por construção (seria 1,0 contra o próprio rótulo)
            assert cells[2:5] == ["—", "—", "—"]
        else:
            assert cells[2] == f"{round(m['bal_acc'], 4):.4f}", key
            assert cells[3] == f"{round(m['f1_forest'], 4):.4f}", key
            assert cells[4] == str(m["n"]), key
        if not isinstance(res["gold"], dict):  # pontos ainda não interpretados
            assert cells[5:11] == ["—"] * 6, key
        # maquina: gpu do config.yaml da rodada ("—" nas rodadas anteriores ao campo)
        conf = yaml.safe_load((d / "config.yaml").read_text(encoding="utf-8"))
        assert cells[11] == (conf.get("gpu") or "—"), key
