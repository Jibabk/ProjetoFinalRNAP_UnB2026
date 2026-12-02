"""Testes de aceite da F1 sobre os dados reais (PLANO §3).

Rodam sobre arquivos gerados pelos scripts 02 e 03 em ``data/``. Quando o arquivo ainda não existe,
o teste pula com o motivo explícito (use ``pytest -rs`` para vê-lo).
"""
from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import zarr
from pyproj import CRS, Transformer
from shapely.geometry import box

from terrafm_temporal.data.app import load_extrema
from terrafm_temporal.data.tiling import Grid
from terrafm_temporal.utils import load_config, repo_path

dcfg = load_config("configs/data.yaml")
acfg = load_config("configs/aoi.yaml")
grid = Grid.from_config(dcfg)

_P4_PENDING = "P4 pending: run scripts/03_app_layers.py --step posses"


def _vector(name: str):
    return repo_path(dcfg["paths"]["vector"]) / name


def _require(path, reason: str = _P4_PENDING) -> None:
    if not path.exists():
        pytest.skip(reason)


@pytest.mark.network
def test_posses_matches_embrapa_reference():
    _require(_vector("posses.gpkg"))
    p = gpd.read_file(_vector("posses.gpkg"))
    ref = acfg["posses"]
    assert abs(p.area.sum() / 1e4 / ref["ref_area_ha"] - 1) <= ref["area_tol"]
    assert (abs(p.to_crs(4326).total_bounds - np.array(ref["ref_bbox"])) <= ref["bbox_tol_deg"]).all()


def test_mini_recorte_outside_test_zone():
    _require(_vector("test_zone.gpkg"))
    tz = gpd.read_file(_vector("test_zone.gpkg")).union_all()
    assert box(*grid.recorte(50, 45).bounds).intersection(tz).area == 0


def test_split_file_has_no_leak():
    splits = repo_path(dcfg["paths"]["splits"])
    _require(splits)
    _require(_vector("test_zone.gpkg"))
    tz = gpd.read_file(_vector("test_zone.gpkg")).union_all()
    df = pd.read_csv(splits)
    assert set(df["split"]) <= {"train", "val", "test"}
    assert df["recorte_id"].is_unique
    for r in df.itertuples():
        touches = box(*grid.recorte(r.row, r.col).bounds).intersection(tz).area > 0
        if r.split in ("train", "val"):
            assert not touches, f"{r.recorte_id} ({r.split}) overlaps the test zone"
        else:
            assert touches, f"{r.recorte_id} is test but does not overlap the test zone"


def test_app_layer_is_valid_single_row_in_grid_crs():
    _require(_vector("app.gpkg"), "app.gpkg missing: run scripts/03_app_layers.py --step app")
    app = gpd.read_file(_vector("app.gpkg"))
    assert len(app) == 1
    assert app.crs is not None
    # o GPKG pode regravar o CRS com o código EPSG equivalente (SIRGAS 2000 / Brazil Albers, mesmos parâmetros do WKT
    # da grade); por isso a checagem compara as coordenadas projetadas de um ponto de Extrema, não o texto do CRS
    lonlat = (-46.35, -22.85)
    xy_app = Transformer.from_crs(4326, app.crs, always_xy=True).transform(*lonlat)
    xy_grid = Transformer.from_crs(4326, CRS.from_wkt(grid.crs_wkt), always_xy=True).transform(*lonlat)
    assert np.allclose(xy_app, xy_grid, atol=0.01)
    assert app.geometry.is_valid.all() and not app.geometry.is_empty.any()
    assert app.geom_type.isin(["Polygon", "MultiPolygon"]).all()
    assert app["area_ha"].iloc[0] > 0
    assert abs(app.area.iloc[0] / 1e4 / app["area_ha"].iloc[0] - 1) < 1e-6


def test_labels_exist_for_every_extrema_recorte():
    labels = repo_path(dcfg["paths"]["labels"])
    _require(labels, "labels missing: run scripts/02_labels_mapbiomas.py")
    cache = repo_path(dcfg["paths"]["raw"]) / "limites" / "extrema_ibge.geojson"
    _require(cache, "extrema_ibge.geojson missing: run scripts/02_labels_mapbiomas.py")
    recortes = grid.recortes_intersecting(load_extrema(dcfg, acfg).geometry.union_all())
    y0, y1 = (int(v) for v in acfg["extrema"]["years"])
    years = list(range(y0, y1 + 1))
    assert recortes
    for r in recortes:
        path = labels / f"{r.id}.zarr"
        assert path.exists(), f"label zarr missing for {r.id}"
        g = zarr.open_group(str(path), mode="r")
        assert g["mb_class"].dtype == np.uint8
        assert g["mb_class"].shape == (len(years), grid.size_px, grid.size_px)
        assert g["year"][:].tolist() == years
