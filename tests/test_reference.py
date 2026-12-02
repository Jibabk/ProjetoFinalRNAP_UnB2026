"""Estratos de trajetória e sorteio dos pontos de referência (PLANO §3.4), só com dados sintéticos."""
import importlib.util

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import yaml
from rasterio.warp import transform
from shapely.geometry import box

from terrafm_temporal.data.mapbiomas import write_labels
from terrafm_temporal.data.reference import (
    sample_points,
    to_reference_table,
    trajectory_strata,
    write_reference_csv,
)
from terrafm_temporal.data.tiling import Grid
from terrafm_temporal.utils import load_config, repo_path

Y = list(range(2017, 2026))


def T(*c):
    return np.array(c, np.uint8)[:, None]


@pytest.mark.parametrize("traj,expected", [
    (T(3, 3, 3, 3, 3, 3, 3, 3, 3), "floresta_estavel"),
    (T(15, 15, 21, 15, 15, 15, 15, 15, 15), "nao_floresta_estavel"),
    (T(15, 15, 15, 21, 3, 3, 3, 3, 3), "ganho"),
    (T(15, 3, 15, 15, 15, 3, 3, 3, 3), "ganho"),          # última transição em 2022
    (T(15, 15, 15, 15, 15, 15, 15, 15, 3), "nenhum"),     # transição em 2025, fora de 2018–2024
    (T(3, 3, 3, 3, 3, 15, 15, 15, 15), "perda"),
    (T(15, 9, 9, 9, 15, 15, 15, 15, 15), "silvicultura"),
    (T(15, 9, 15, 15, 15, 15, 15, 15, 15), "nenhum"),     # 1 ano de silvicultura: não é estável nem silvicultura
    (T(0, 3, 3, 3, 3, 3, 3, 3, 3), "nenhum")])
def test_trajectory_strata(traj, expected):
    assert trajectory_strata(traj, Y, (2018, 2024), 3)[0] == expected


def test_trajectory_strata_keeps_shape_and_works_pixelwise():
    cls = np.stack([np.full((2, 3), 3, np.uint8)] * 9)
    cls[:, 1, 2] = T(15, 15, 15, 21, 3, 3, 3, 3, 3)[:, 0]
    out = trajectory_strata(cls, Y, (2018, 2024), 3)
    assert out.shape == (2, 3)
    assert out[1, 2] == "ganho" and (out == "floresta_estavel").sum() == 5


def _grid():
    return Grid.from_config(load_config("configs/data.yaml"))


def _cands():
    """5 'ganho' em posses e 50 em val, espaçados 100 m; val fica a 10 km das posses."""
    posses = pd.DataFrame({"x": 5.8e6 + 100.0 * np.arange(5), "y": 8.8e6, "estrato": "ganho", "regiao": "posses"})
    val = pd.DataFrame({"x": 5.81e6 + 100.0 * np.arange(50), "y": 8.8e6, "estrato": "ganho", "regiao": "val"})
    return pd.concat([posses, val], ignore_index=True)


cands = _cands()
pts = sample_points(cands, {"ganho": 10}, 60, seed=2026)


def test_sample_points_quota_completion_and_spacing():
    assert len(pts) == 10 and (pts.regiao == "posses").sum() == 5
    xy = pts[["x", "y"]].to_numpy()
    dist = np.hypot(*(xy[:, None, :] - xy[None, :, :]).transpose(2, 0, 1))
    assert dist[np.triu_indices(len(xy), 1)].min() >= 60       # numpy puro: o scipy não está no environment.yml
    assert pts.equals(sample_points(cands, {"ganho": 10}, 60, seed=2026))
    assert list(pts.columns) == list(cands.columns) + ["id"]


def test_sample_points_spacing_applies_across_strata_and_regions():
    # os candidatos de dois estratos coincidem no espaço: só um pode sobrar por local
    xs = 100.0 * np.arange(6)
    c = pd.concat([pd.DataFrame({"x": xs, "y": 0.0, "estrato": e, "regiao": "posses"}) for e in ("perda", "ganho")],
                  ignore_index=True)
    out = sample_points(c, {"perda": 6, "ganho": 6}, 60, seed=1)
    assert len(out) == 6 and out.estrato.value_counts().to_dict() == {"perda": 6}


def test_sample_points_returns_shortfall_without_failing():
    out = sample_points(cands, {"ganho": 500}, 60, seed=2026)
    assert len(out) == 55


def test_sample_points_dense_candidates_respect_spacing():
    xs, ys = np.meshgrid(10.0 * np.arange(60), 10.0 * np.arange(60))   # pixels de 10 m
    c = pd.DataFrame({"x": xs.ravel(), "y": ys.ravel(), "estrato": "floresta_estavel", "regiao": "val"})
    out = sample_points(c, {"floresta_estavel": 40}, 60, seed=7)
    xy = out[["x", "y"]].to_numpy()
    d = np.hypot(*(xy[:, None, :] - xy[None, :, :]).transpose(2, 0, 1))
    assert len(out) == 40 and d[np.triu_indices(40, 1)].min() >= 60


def _pts_in_extrema():
    grid = _grid()
    (x,), (y,) = transform("EPSG:4326", grid.crs, [-46.20], [-22.85])
    df = pd.DataFrame({"x": [x, x + 100.0], "y": [y, y], "estrato": ["ganho", "perda"], "regiao": ["posses", "val"]})
    df["id"] = ["P001", "P002"]
    return grid, df


def test_reference_table_columns_and_empty_labels():
    grid, p = _pts_in_extrema()
    t = to_reference_table(p, grid, Y)
    assert list(t.columns) == ["id", "lon", "lat", "estrato"] + [f"y{y}" for y in Y] + ["fonte", "obs"]
    assert t[[f"y{y}" for y in Y]].isna().all().all()
    assert t.fonte.isna().all()
    assert t.id.tolist() == ["P001", "P002"]
    assert t.lon.between(-46.21, -46.19).all() and t.lat.between(-22.86, -22.84).all()
    assert (t.lon.round(6) == t.lon).all()
    assert t.obs.tolist()[1] == "completado com recorte de validação" and not t.obs.tolist()[0]


def test_reference_table_generates_ids_when_missing():
    grid, p = _pts_in_extrema()
    t = to_reference_table(p.drop(columns="id"), grid, Y)
    assert t.id.tolist() == ["P001", "P002"]


def test_sample_points_ids_are_sequential():
    assert pts.id.tolist() == [f"P{i:03d}" for i in range(1, 11)]


def test_write_reference_csv_refuses_overwrite(tmp_path):
    grid, p = _pts_in_extrema()
    t = to_reference_table(p, grid, Y)
    f = tmp_path / "pontos_referencia.csv"
    f.write_text("id,y2017\nP001,1\n")
    with pytest.raises(FileExistsError):
        write_reference_csv(t, f)
    assert f.read_text() == "id,y2017\nP001,1\n"


def test_write_reference_csv_creates_file_with_empty_labels(tmp_path):
    grid, p = _pts_in_extrema()
    t = to_reference_table(p, grid, Y)
    f = tmp_path / "gold" / "pontos_referencia.csv"
    write_reference_csv(t, f)
    back = pd.read_csv(f)
    assert list(back.columns) == list(t.columns) and len(back) == 2
    assert back[[f"y{y}" for y in Y]].isna().all().all()


# ---------- script de ponta a ponta, tudo sintético ----------

_spec = importlib.util.spec_from_file_location("refscript", repo_path("scripts/03b_reference_points.py"))
refscript = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(refscript)

_TRAJ = {  # faixas de 60 linhas do recorte: uma trajetória por faixa
    "floresta_estavel": (3,) * 9,
    "ganho": (15, 15, 15, 15, 3, 3, 3, 3, 3),
    "perda": (3, 3, 3, 3, 3, 15, 15, 15, 15),
    "silvicultura": (15, 9, 9, 9, 9, 15, 15, 15, 15),
    "nao_floresta_estavel": (15,) * 9,
}


def _synthetic_labels():
    cls = np.zeros((9, 224, 224), np.uint8)
    for k, traj in enumerate(_TRAJ.values()):
        cls[:, 45 * k:45 * (k + 1), :] = np.array(traj, np.uint8)[:, None, None]
    return cls                       # as últimas linhas (225 > 224) não existem: 5 faixas de 45 cobrem tudo


def _synthetic_project(tmp_path, quotas):
    grid = _grid()
    cfg = load_config("configs/data.yaml")
    ids = {"test": grid.recorte(10, 20), "val": grid.recorte(10, 21), "train": grid.recorte(10, 22)}
    for r in ids.values():
        write_labels(tmp_path / "labels" / f"{r.id}.zarr", Y, _synthetic_labels())
    pd.DataFrame({
        "recorte_id": [r.id for r in ids.values()], "row": [10] * 3, "col": [20, 21, 22],
        "x_min": [r.bounds[0] for r in ids.values()], "y_max": [r.bounds[3] for r in ids.values()],
        "split": list(ids), "block": ["b"] * 3,
    }).to_csv(tmp_path / "splits.csv", index=False)
    t = ids["test"].bounds                    # xmin, ymin, xmax, ymax
    vector = tmp_path / "vector"
    vector.mkdir()
    # Posses: as linhas 0–135 do recorte de teste (floresta, ganho e perda); APP: faixa de 400 m dentro delas
    gpd.GeoDataFrame(geometry=[box(t[0], t[3] - 1350, t[2], t[3])], crs=grid.crs_wkt).to_file(vector / "posses.gpkg", driver="GPKG")
    gpd.GeoDataFrame(geometry=[box(t[0], t[3] - 600, t[2], t[3] - 200)], crs=grid.crs_wkt).to_file(vector / "app.gpkg", driver="GPKG")
    cfg["paths"].update({"labels": str(tmp_path / "labels"), "splits": str(tmp_path / "splits.csv"),
                         "vector": str(vector), "gold": str(tmp_path / "gold" / "pontos_referencia.csv")})
    cfg["reference"]["quotas"] = quotas
    cfg_path = tmp_path / "data.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return cfg_path, ids, cfg


def test_script_end_to_end_synthetic(tmp_path, capsys):
    quotas = {"floresta_estavel": 5, "nao_floresta_estavel": 4, "ganho": 6, "perda": 3, "silvicultura": 3, "app_aleatorio": 3}
    cfg_path, ids, cfg = _synthetic_project(tmp_path, quotas)
    assert refscript.main(["--config", str(cfg_path)]) == 0
    out = capsys.readouterr().out
    # Posses cobrem floresta, ganho e perda; nao_floresta e silvicultura só existem no recorte de validação
    assert "GOLD floresta_estavel=5+0" in out and "GOLD ganho=6+0" in out and "GOLD perda=3+0" in out
    assert "GOLD nao_floresta_estavel=0+4" in out and "GOLD silvicultura=0+3" in out
    assert "GOLD app_aleatorio=3+0" in out and "WARN" not in out
    t = pd.read_csv(cfg["paths"]["gold"])
    assert list(t.columns) == ["id", "lon", "lat", "estrato"] + [f"y{y}" for y in Y] + ["fonte", "obs"]
    assert len(t) == sum(quotas.values()) and t.id.is_unique
    assert t[[f"y{y}" for y in Y]].isna().all().all() and t.fonte.isna().all()
    assert (t.obs.notna() == t.estrato.isin(["nao_floresta_estavel", "silvicultura"])).all()
    # os pontos do treino nunca aparecem: lon/lat de cada ponto cai no recorte de teste ou no de validação
    grid = _grid()
    xs, ys = transform("EPSG:4326", grid.crs, t.lon.tolist(), t.lat.tolist())
    rec = {grid.recorte_at(x, y).id for x, y in zip(xs, ys)}
    assert rec == {ids["test"].id, ids["val"].id}
    # segunda rodada recusa sobrescrever e não mexe no arquivo
    before = repo_path(cfg["paths"]["gold"]).read_bytes()
    assert refscript.main(["--config", str(cfg_path)]) == 1
    assert repo_path(cfg["paths"]["gold"]).read_bytes() == before


def test_script_warns_when_quota_not_reached(tmp_path, capsys):
    quotas = {"floresta_estavel": 5, "silvicultura": 100000}
    cfg_path, _, cfg = _synthetic_project(tmp_path, quotas)
    assert refscript.main(["--config", str(cfg_path)]) == 0
    out = capsys.readouterr().out
    assert "GOLD floresta_estavel=5+0" in out
    assert "WARN silvicultura" in out and "quota=100000" in out
    assert len(pd.read_csv(cfg["paths"]["gold"])) < 5 + 100000
