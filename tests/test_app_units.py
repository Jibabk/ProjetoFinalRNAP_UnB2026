"""Unidades de APP por imóvel do CAR (F5, Task 3), sobre um GPKG sintético do SICAR."""
from __future__ import annotations

import geopandas as gpd
import pytest
from shapely.geometry import Polygon, box

from terrafm_temporal.data.app import load_sicar_app_units

TEMA = "Área de Preservação Permanente"
FILTER = {"tema_field": "nom_tema", "tema_contains": TEMA}
CRS = "EPSG:31983"  # UTM 23S, métrico
# Quadrados de ~100 m em torno de (-46.3, -22.85), definidos em graus e levados para o CRS métrico.
X0, Y0, D = -46.30, -22.85, 0.001


def _sq(i: int, j: int = 0, w: float = 1.0):
    return box(X0 + i * D, Y0 + j * D, X0 + (i + w) * D, Y0 + (j + 1) * D)


@pytest.fixture
def sicar(tmp_path):
    bowtie = Polygon([(X0 + 5 * D, Y0), (X0 + 6 * D, Y0 + D), (X0 + 6 * D, Y0), (X0 + 5 * D, Y0 + D)])  # inválido
    rows = [
        ("A", TEMA, _sq(0)),
        ("A", TEMA, _sq(1)),  # imóvel A: duas feições vizinhas
        ("B", TEMA, _sq(3)),
        ("B", "Vereda", _sq(4)),  # tema fora do filtro
        ("C", TEMA, bowtie),  # geometria inválida
        ("D", "Vereda", _sq(8)),  # imóvel só com tema fora do filtro
    ]
    g = gpd.GeoDataFrame(
        {"cod_imovel": [r[0] for r in rows], "nom_tema": [r[1] for r in rows]},
        geometry=[r[2] for r in rows], crs="EPSG:4326",
    )
    d = tmp_path / "sicar"
    d.mkdir()
    g.to_file(d / "MG_Extrema_APP.gpkg", layer="APP", driver="GPKG")
    return d


def _clip(minx_i: float, maxx_i: float):
    g = gpd.GeoDataFrame(geometry=[box(X0 + minx_i * D, Y0 - D, X0 + maxx_i * D, Y0 + 2 * D)], crs="EPSG:4326")
    return g.to_crs(CRS)


def test_units_group_by_imovel(sicar):
    u = load_sicar_app_units(sicar, _clip(-1, 20), **FILTER)
    assert list(u.columns) == ["cod_imovel", "area_ha", "geometry"]
    assert sorted(u.cod_imovel) == ["A", "B", "C"]
    assert u.cod_imovel.is_unique
    assert u.crs == _clip(0, 1).crs
    a = u.set_index("cod_imovel").area_ha
    assert a["A"] == pytest.approx(2 * a["B"], rel=0.01)  # A tem duas feições de mesmo tamanho; B uma
    assert a["C"] > 0  # o laço inválido foi reparado, sem perder área


def test_units_respect_theme_filter(sicar):
    u = load_sicar_app_units(sicar, _clip(-1, 20), **FILTER)
    assert "D" not in set(u.cod_imovel)  # só tema fora do filtro
    b = u.set_index("cod_imovel").loc["B"]
    one = load_sicar_app_units(sicar, _clip(-1, 20), **FILTER).set_index("cod_imovel").area_ha["A"] / 2
    assert b.area_ha == pytest.approx(one, rel=0.01)  # a feição "Vereda" de B não entra


def test_units_clip_to_polygon(sicar):
    # o recorte cobre só o primeiro quadrado de A: B e C saem (vazios), A fica com meia área
    full = load_sicar_app_units(sicar, _clip(-1, 20), **FILTER).set_index("cod_imovel").area_ha
    u = load_sicar_app_units(sicar, _clip(-1, 1), **FILTER)
    assert list(u.cod_imovel) == ["A"]
    assert u.area_ha.iloc[0] == pytest.approx(full["A"] / 2, rel=0.01)
    assert u.geometry.iloc[0].within(_clip(-1, 1).geometry.iloc[0].buffer(1e-6))
