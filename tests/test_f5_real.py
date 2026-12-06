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
    torch.manual_seed(2026)
    model = build_model(mcfg).to(dev).eval()
    ds = TokenDataset(dcfg, "train", aoi="extrema", annual=True)
    item = next(iter(DataLoader(ds, batch_size=1, shuffle=False)))
    batch = {k: (v.to(dev) if isinstance(v, torch.Tensor) else v) for k, v in item.items()}
    with torch.no_grad():
        logits = model(batch)
    assert tuple(logits.shape) == (1, 9, 224, 224)
    assert bool(torch.isfinite(logits).all())


# --- Aceites da F5: rodadas, tabelas e rodadas da F3/F4 intactas -------------------------------------------
# Pastas exatas: há rodadas de fumaça no mini com o mesmo nome-base.

import hashlib
import json

F5_NEW = {  # pasta -> semente
    "20261204-1807_p_mamba_a1_nominal": 2026,
    "20261204-1822_p_mamba_a1_nodate": 2026,
    "20261204-1833_p_mamba_a3_keep": 2026,
    "20261206-1456_p_mamba": 2027,
    "20261206-1511_p_mamba": 2028,
    "20261206-1528_b3": 2027,
    "20261206-1540_b3": 2028,
}
F5_GROUPS = {  # grupo da tabela final -> rodadas
    "p_mamba": ["20261204-1612_p_mamba", "20261206-1456_p_mamba", "20261206-1511_p_mamba"],
    "b3": ["20261204-1629_b3", "20261206-1528_b3", "20261206-1540_b3"],
    "p_ltae": ["20261204-1637_p_ltae"],
    "b2": ["20261204-1653_b2"],
    "b1": ["20261204-1656_b1"],
    "ref_mapbiomas": ["20261204-1656_ref_mapbiomas"],
}
F5_APP_REPORT = "20261206-1555_app_report"
F5_ONSET_K = "20261206-1555_onset_k"


def _run(name: str) -> Path:
    return repo_path("outputs/runs") / name


def _config(name: str) -> dict:
    return yaml.safe_load((_run(name) / "config.yaml").read_text(encoding="utf-8"))


def _table_rows(fname: str) -> list[list[str]]:
    lines = (repo_path(dcfg["paths"]["tables"]) / fname).read_text(encoding="utf-8").splitlines()
    return [[c.strip() for c in ln.strip("|").split("|")]
            for ln in lines if ln.startswith("|") and not ln.startswith("|---") and not ln.startswith("| modelo")]


def test_f5_runs_have_required_files():
    for name, seed in F5_NEW.items():
        d = _run(name)
        for fname in ["config.yaml", "metrics.json", "train_log.csv", "model.pth", "eval_val.json", "eval_test.json"]:
            assert (d / fname).is_file(), f"{name} lacks {fname}"
        assert (d / "pred_test").is_dir(), f"{name} lacks pred_test/"
        cfg = _config(name)
        assert cfg["seed"] == seed, name
        assert cfg["train"]["seed"] == seed, name
        assert cfg["git_dirty"] is False, name
        assert cfg.get("git_commit"), name
    for name in (F5_APP_REPORT, F5_ONSET_K):
        d = _run(name)
        assert (d / "config.yaml").is_file() and (d / "metrics.json").is_file(), name
        assert _config(name)["git_dirty"] is False, name


@pytest.mark.parametrize("split", ["test", "val"])
def test_f5_final_table_matches_eval_files(split):
    rows = {r[0]: r for r in _table_rows(f"f5_final_{split}.md")}
    assert set(rows) == set(F5_GROUPS)
    for group, names in F5_GROUPS.items():
        r = rows[group]
        assert r[1] == str(len(names)), group
        if group == "ref_mapbiomas":  # a referência é o próprio rótulo: colunas por pixel são "—"
            assert r[2:4] == ["—", "—"], group
            continue
        for col, key in ((2, "bal_acc"), (3, "f1_forest")):
            vals = [json.loads((_run(n) / f"eval_{split}.json").read_text(encoding="utf-8"))["pixel"]["all"][key]
                    for n in names]
            mean = round(float(np.mean(vals)), 4)
            if len(vals) > 1:
                expected = f"{mean:.4f} ± {round(float(np.std(vals, ddof=1)), 4):.4f}"
            else:
                expected = f"{mean:.4f}"
            assert r[col] == expected, f"{split} {group} {key}: {r[col]} != {expected}"


def test_f5_app_table_matches_metrics():
    metrics = json.loads((_run(F5_APP_REPORT) / "metrics.json").read_text(encoding="utf-8"))
    rows = {r[1]: r for r in _table_rows("f5_app.md")}
    assert set(rows) == set(metrics["runs"])
    for name, m in metrics["runs"].items():
        r = rows[name]
        assert r[0] == name.split("_", 1)[1], name
        assert r[2] == f"{round(m['mae'], 4):.4f}", name
        assert r[3] == str(m["n_units"]), name
        for col, lam in ((4, "0.5"), (5, "0.7"), (6, "0.9")):
            assert r[col] == f"{round(m['lambdas'][lam]['agree'], 4):.4f}", (name, lam)
        assert r[7] == str(m["lambdas"]["0.7"]["n_alert_model"]), name
        assert r[8] == str(m["lambdas"]["0.7"]["n_alert_ref"]), name
    assert metrics["outside_px"] == 0
    ref = metrics["runs"]["20261204-1656_ref_mapbiomas"]  # controle: erro 0 por construção
    assert ref["mae"] == 0.0


def test_f3_f4_runs_untouched():
    """Os arquivos de F3/F4 listados no manifesto têm o mesmo SHA-256 (manifesto somente leitura)."""
    manifest = json.loads(repo_path("outputs/manifests/f3_f4_runs_sha256.json").read_text(encoding="utf-8"))
    files = manifest["files"]
    assert len(files) == 22
    for rel, sha in files.items():
        h = hashlib.sha256()
        with open(repo_path(rel), "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        assert h.hexdigest() == sha, f"{rel} changed"
