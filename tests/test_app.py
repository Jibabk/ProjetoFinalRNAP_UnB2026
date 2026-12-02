"""APP do pacote SICAR e zona de teste (PLANO §3.5), sem rede."""
import importlib.util
import math
import zipfile
from pathlib import Path

import geopandas as gpd
import pandas as pd
import pyogrio
import pytest
import shapely
from shapely.geometry import MultiPolygon, Polygon, box

from terrafm_temporal.data.app import load_sicar_app
from terrafm_temporal.data.app import test_zone as make_test_zone
from terrafm_temporal.data.tiling import Grid
from terrafm_temporal.utils import load_config, repo_path

# "Extrema" sintética: caixa em lon/lat ao redor do município, projetada para a grade BDC.
EXTREMA_LL = box(-46.40, -23.00, -46.20, -22.80)


@pytest.fixture(scope="module")
def data_cfg():
    return load_config("configs/data.yaml")


@pytest.fixture()
def extrema(data_cfg):
    g = gpd.GeoDataFrame(geometry=[EXTREMA_LL], crs="EPSG:4326")
    return g.to_crs(Grid.from_config(data_cfg).crs_wkt)


def _write_shp_zip(zip_path: Path, stem: str, geoms, tmp: Path) -> None:
    """Grava ``stem.shp`` (EPSG:4674) e seus arquivos auxiliares num zip."""
    d = tmp / f"_{stem}"
    d.mkdir(parents=True, exist_ok=True)
    tema = "Área de Preservação Permanente de Rios até 10 metros"
    gdf = gpd.GeoDataFrame({"id": range(len(geoms)), "nom_tema": tema}, geometry=geoms, crs="EPSG:4674")
    gdf.to_file(d / f"{stem}.shp")
    with zipfile.ZipFile(zip_path, "w") as z:
        for f in d.iterdir():
            z.write(f, f"pasta/{f.name}")  # dentro de uma subpasta, como nos pacotes do SICAR


def _package(tmp_path: Path, with_app: bool = True) -> Path:
    """Pacote falso: zip externo com AREA_IMOVEL.zip e, se pedido, APP.zip e um decoy 'APPROVED'."""
    work = tmp_path / "work"
    work.mkdir()
    _write_shp_zip(work / "AREA_IMOVEL.zip", "AREA_IMOVEL", [box(-46.35, -22.95, -46.25, -22.85)], work)
    members = [work / "AREA_IMOVEL.zip"]
    if with_app:
        app_polys = [
            box(-46.36, -22.90, -46.30, -22.86),  # dentro de Extrema
            box(-46.33, -22.88, -46.28, -22.84),  # sobrepõe a anterior: a dissolução funde as duas
            box(-46.25, -22.90, -46.10, -22.86),  # ultrapassa o limite leste: o recorte corta
        ]
        _write_shp_zip(work / "APP.zip", "APP", app_polys, work)
        _write_shp_zip(work / "APPROVED.zip", "APPROVED", [box(-46.39, -22.99, -46.38, -22.98)], work)
        members += [work / "APP.zip", work / "APPROVED.zip"]
    sicar = tmp_path / "sicar"
    sicar.mkdir()
    with zipfile.ZipFile(sicar / "pacote_SICAR.zip", "w") as z:
        for m in members:
            z.write(m, m.name)
    return sicar


TEMA_APP = "Área de Preservação Permanente de Rios até 10 metros"
TEMA_RECOMPOR = "Área de Preservação Permanente a Recompor de Rios até 10 metros"
# Geometrias do GPKG sintético, no estilo do SICAR (EPSG:4326, camada APP com temas mistos).
BOX_APP = box(-46.36, -22.90, -46.30, -22.86)
BOX_RECOMPOR = box(-46.33, -22.88, -46.28, -22.84)  # sobrepõe a anterior: o dissolve funde as duas
BOX_VEREDA = box(-46.38, -22.98, -46.37, -22.97)
BOX_TOPO = box(-46.26, -22.98, -46.25, -22.97)
BOX_DECLIV = box(-46.30, -22.99, -46.29, -22.98)
BOX_APP_PLUS_RECOMPOR_AREA = BOX_APP.union(BOX_RECOMPOR).area


def _write_gpkg(path: Path, rows, layer: str = "APP", with_dicionario: bool = True, tema_field: str | None = "nom_tema") -> Path:
    """GPKG no estilo do SICAR: camada de APP (EPSG:4326) e, se pedido, a tabela DICIONARIO sem geometria."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {"cod_imovel": [f"MG-{i}" for i in range(len(rows))]}
    if tema_field:
        data[tema_field] = [t for t, _ in rows]
    gpd.GeoDataFrame(data, geometry=[g for _, g in rows], crs="EPSG:4326").to_file(path, layer=layer, driver="GPKG")
    if with_dicionario:
        dic = pd.DataFrame({"name_column": ["nom_tema"], "srid": [4674]})
        pyogrio.write_dataframe(dic, path, layer="DICIONARIO", driver="GPKG", append=True)
    return path


MIXED_ROWS = [
    (TEMA_APP, BOX_APP),
    (TEMA_RECOMPOR, BOX_RECOMPOR),
    ("Vereda", BOX_VEREDA),
    ("Área de topo de morro", BOX_TOPO),
    ("Área de declividade maior que 45 graus", BOX_DECLIV),
]
FILTER = {"tema_field": "nom_tema", "tema_contains": "Área de Preservação Permanente"}


def _assert_only_app_themes(app, extrema):
    assert app.crs == extrema.crs and len(app) == 1 and app.is_valid.all()
    ll = app.to_crs("EPSG:4326").union_all()
    assert ll.area == pytest.approx(BOX_APP_PLUS_RECOMPOR_AREA, rel=1e-3)  # só APP + a Recompor, dissolvidos
    assert not ll.intersects(BOX_VEREDA) and not ll.intersects(BOX_TOPO) and not ll.intersects(BOX_DECLIV)
    assert app["area_ha"].iloc[0] == pytest.approx(app.geometry.area.iloc[0] / 1e4)


def test_load_sicar_app_gpkg_loose_filters_themes(tmp_path, extrema):
    sicar = tmp_path / "sicar"
    _write_gpkg(sicar / "MG_Extrema_APP.gpkg", MIXED_ROWS)
    _assert_only_app_themes(load_sicar_app(sicar, extrema, **FILTER), extrema)


def test_load_sicar_app_repairs_degenerate_part_in_multipolygon(tmp_path, extrema):
    """Regressão: MultiPolygon inválido (bow-tie + parte degenerada de 4 pontos iguais) do SICAR real.

    O ``make_valid`` padrão (linework) levanta 'Overlay input is mixed-dimension' nesse caso;
    com ``method='structure'`` e só as partes poligonais, a área do bow-tie e da caixa se preserva.
    """
    bowtie = Polygon([(-46.36, -22.90), (-46.30, -22.86), (-46.30, -22.90), (-46.36, -22.86)])
    degenerate = Polygon([(-46.32, -22.88)] * 4)  # 4 vértices iguais: 'Too few points in geometry component'
    far_box = box(-46.28, -22.99, -46.27, -22.98)
    bad = MultiPolygon([degenerate, bowtie, far_box])  # parte degenerada primeiro, como na feição real
    assert not bad.is_valid and bad.area > 0
    with pytest.raises(shapely.errors.GEOSException):
        shapely.make_valid(bad)  # confirma que o caso reproduz a falha do make_valid padrão
    sicar = tmp_path / "sicar"
    _write_gpkg(sicar / "MG_Extrema_APP.gpkg", [(TEMA_APP, bad), (TEMA_APP, BOX_RECOMPOR)])
    assert not gpd.read_file(sicar / "MG_Extrema_APP.gpkg", layer="APP").geometry.iloc[0].is_valid  # o GPKG guarda a feição inválida
    app = load_sicar_app(sicar, extrema, **FILTER)
    assert len(app) == 1 and app.is_valid.all() and app.geometry.iloc[0].geom_type == "MultiPolygon"
    two_triangles = shapely.make_valid(bowtie, method="structure")  # o bow-tie vira 2 triângulos, sem perda de área
    expected = two_triangles.union(far_box).union(BOX_RECOMPOR).area  # sem a parte degenerada, que tem área 0
    got = app.to_crs("EPSG:4326").union_all()
    assert got.area == pytest.approx(expected, rel=1e-3)
    assert app["area_ha"].iloc[0] == pytest.approx(app.geometry.area.iloc[0] / 1e4)


def test_load_sicar_app_gpkg_in_nested_zip(tmp_path, extrema):
    gpkg = _write_gpkg(tmp_path / "work" / "MG_Extrema_APP.gpkg", MIXED_ROWS)
    inner = tmp_path / "work" / "inner.zip"
    with zipfile.ZipFile(inner, "w") as z:
        z.write(gpkg, f"pasta/{gpkg.name}")
    sicar = tmp_path / "sicar"
    sicar.mkdir()
    with zipfile.ZipFile(sicar / "pacote.zip", "w") as z:
        z.write(inner, inner.name)
    _assert_only_app_themes(load_sicar_app(sicar, extrema, **FILTER), extrema)


def test_load_sicar_app_gpkg_without_filter_keeps_all_themes(tmp_path, extrema):
    sicar = tmp_path / "sicar"
    _write_gpkg(sicar / "MG_Extrema_APP.gpkg", MIXED_ROWS)
    app = load_sicar_app(sicar, extrema)  # sem filtro: padrão do parâmetro
    assert app.to_crs("EPSG:4326").union_all().intersects(BOX_VEREDA)


def test_load_sicar_app_gpkg_theme_match_ignores_accents_and_case(tmp_path, extrema):
    sicar = tmp_path / "sicar"
    _write_gpkg(sicar / "MG_Extrema_APP.gpkg", [("AREA DE PRESERVACAO PERMANENTE DE RIOS", BOX_APP), ("Vereda", BOX_VEREDA)])
    app = load_sicar_app(sicar, extrema, **FILTER)
    assert app.to_crs("EPSG:4326").union_all().area == pytest.approx(BOX_APP.area, rel=1e-3)


def test_load_sicar_app_gpkg_only_dicionario(tmp_path, extrema):
    """Sem camada com geometria nem camada de APP, o erro leva à Tarefa 11 (APP derivada da drenagem)."""
    sicar = tmp_path / "sicar"
    sicar.mkdir()
    pyogrio.write_dataframe(pd.DataFrame({"name_column": ["nom_tema"]}), sicar / "dic.gpkg", layer="DICIONARIO", driver="GPKG")
    with pytest.raises(FileNotFoundError, match="no APP layer in SICAR package"):
        load_sicar_app(sicar, extrema, **FILTER)


def test_load_sicar_app_gpkg_layer_without_theme_field(tmp_path, extrema):
    sicar = tmp_path / "sicar"
    _write_gpkg(sicar / "MG_Extrema_APP.gpkg", MIXED_ROWS, tema_field=None)
    with pytest.raises(ValueError, match="nom_tema"):
        load_sicar_app(sicar, extrema, **FILTER)


def test_load_sicar_app_gpkg_no_feature_passes_filter(tmp_path, extrema):
    sicar = tmp_path / "sicar"
    _write_gpkg(sicar / "MG_Extrema_APP.gpkg", [("Vereda", BOX_VEREDA), ("Área de topo de morro", BOX_TOPO)])
    with pytest.raises(ValueError, match="Área de Preservação Permanente"):
        load_sicar_app(sicar, extrema, **FILTER)


@pytest.mark.parametrize("layer", ["APP", "app_rios", "APPS", "Área de Preservação Permanente", "AREA DE PRESERVACAO PERMANENTE"])
def test_load_sicar_app_gpkg_layer_name_recognised(tmp_path, extrema, layer):
    sicar = tmp_path / "sicar"
    _write_gpkg(sicar / "pacote.gpkg", [(TEMA_APP, BOX_APP)], layer=layer)
    app = load_sicar_app(sicar, extrema, **FILTER)
    assert app.to_crs("EPSG:4326").union_all().area == pytest.approx(BOX_APP.area, rel=1e-3)


@pytest.mark.parametrize("layer", ["APPROVED", "AREA_IMOVEL"])
def test_load_sicar_app_gpkg_other_layer_ignored(tmp_path, extrema, layer):
    sicar = tmp_path / "sicar"
    _write_gpkg(sicar / "pacote.gpkg", [(TEMA_APP, BOX_APP)], layer=layer)
    with pytest.raises(FileNotFoundError, match="no APP layer in SICAR package"):
        load_sicar_app(sicar, extrema, **FILTER)


def test_data_cfg_has_theme_filter(data_cfg):
    assert data_cfg["app"]["sicar_tema_field"] == "nom_tema"
    assert data_cfg["app"]["sicar_tema_contains"] == "Área de Preservação Permanente"


def test_step_app_uses_theme_filter_from_yaml(tmp_path, data_cfg, extrema, capsys):
    """``--step app`` repassa o filtro do YAML: com um GPKG de temas mistos, só os temas de APP entram."""
    spec = importlib.util.spec_from_file_location("layers", repo_path("scripts/03_app_layers.py"))
    layers = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(layers)
    sicar = tmp_path / "sicar"
    _write_gpkg(sicar / "MG_Extrema_APP.gpkg", MIXED_ROWS)
    raw = tmp_path / "raw"
    (raw / "limites").mkdir(parents=True)
    extrema.to_crs("EPSG:4326").to_file(raw / "limites" / "extrema_ibge.geojson", driver="GeoJSON")
    cfg = {
        **data_cfg,
        "paths": {**data_cfg["paths"], "raw": str(raw), "vector": str(tmp_path / "vector")},
        "app": {**data_cfg["app"], "sicar_dir": str(sicar)},
    }
    layers.step_app(cfg, {"extrema": {"ibge_code": 3125101}})
    assert capsys.readouterr().out.strip().endswith("source=sicar")
    gravado = gpd.read_file(tmp_path / "vector" / "app.gpkg").to_crs(extrema.crs)  # o GPKG regrava o WKT como EPSG
    _assert_only_app_themes(gravado, extrema)


def test_load_sicar_app_clips_and_dissolves(tmp_path, extrema):
    app = load_sicar_app(_package(tmp_path), extrema)
    assert app.crs == extrema.crs and len(app) == 1 and app.is_valid.all()
    assert app.union_all().within(extrema.union_all().buffer(0.01))
    # o polígono que ultrapassa o limite foi cortado; o decoy APPROVED não entrou
    ll = app.to_crs("EPSG:4674").union_all()
    assert ll.bounds[2] <= -46.20 + 1e-6 and ll.bounds[0] >= -46.36 - 1e-6
    assert ll.area == pytest.approx(
        box(-46.36, -22.90, -46.30, -22.86).union(box(-46.33, -22.88, -46.28, -22.84)).area
        + box(-46.25, -22.90, -46.20, -22.86).area,
        rel=1e-3,
    )
    assert app["area_ha"].iloc[0] == pytest.approx(app.geometry.area.iloc[0] / 1e4)


def test_load_sicar_app_missing_layer(tmp_path, extrema):
    with pytest.raises(FileNotFoundError, match="APP"):
        load_sicar_app(_package(tmp_path, with_app=False), extrema)


def test_load_sicar_app_missing_dir(tmp_path, extrema):
    with pytest.raises(FileNotFoundError, match="no APP layer in SICAR package"):
        load_sicar_app(tmp_path / "nao_existe", extrema)


def test_test_zone_buffer(data_cfg):
    grid = Grid.from_config(data_cfg)
    tz = make_test_zone(gpd.GeoDataFrame(geometry=[box(0, 0, 1000, 1000)], crs=grid.crs), 500)
    assert abs(tz.area.sum() - (1000 * 1000 + 4 * 1000 * 500 + math.pi * 500**2)) < 2e3


def test_step_app_writes_gpkg(tmp_path, data_cfg, extrema, capsys):
    """O passo ``--step app`` grava ``app.gpkg`` e imprime a linha de resumo."""
    spec = importlib.util.spec_from_file_location("layers", repo_path("scripts/03_app_layers.py"))
    layers = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(layers)

    sicar = _package(tmp_path)
    raw = tmp_path / "raw"
    (raw / "limites").mkdir(parents=True)
    extrema.to_crs("EPSG:4326").to_file(raw / "limites" / "extrema_ibge.geojson", driver="GeoJSON")
    cfg = {
        **data_cfg,
        "paths": {**data_cfg["paths"], "raw": str(raw), "vector": str(tmp_path / "vector")},
        "app": {**data_cfg["app"], "sicar_dir": str(sicar)},
    }
    aoi_cfg = {"extrema": {"ibge_code": 3125101}}
    layers.step_app(cfg, aoi_cfg)
    out = capsys.readouterr().out
    assert out.startswith("APP area_ha=") and out.strip().endswith("source=sicar")
    assert len(gpd.read_file(tmp_path / "vector" / "app.gpkg")) == 1
