"""Grade de recortes alinhada ao BDC_SM_V2 e limite de Extrema (PLANO §3)."""
import pytest
import rasterio
from pyproj import Transformer
from pystac_client import Client
from rasterio.transform import Affine
from rasterio.windows import Window
from shapely.geometry import box

from terrafm_temporal.data.app import load_extrema
from terrafm_temporal.data.tiling import Grid
from terrafm_temporal.utils import load_config


def _grid():
    return Grid.from_config(load_config("configs/data.yaml"))


def test_grid_is_bdc_lattice():
    g = _grid()
    r = g.recorte(0, 0)
    assert g.res == 10 and g.size_px == 224 and r.id == "r000c000"
    assert r.bounds == (5686400.0, 8891200.0 - 2240, 5686400.0 + 2240, 8891200.0)
    assert r.transform == Affine(10, 0, 5686400.0, 0, -10, 8891200.0)


def test_recorte_at_inverts_recorte():
    g = _grid()
    r = g.recorte(50, 45)
    assert g.recorte_at(r.bounds[0], r.bounds[3]) == r  # canto NW
    assert g.recorte_at(r.bounds[2] - 0.01, r.bounds[1] + 0.01) == r


def test_recortes_intersecting_box():
    g = _grid()
    a, b = g.recorte(10, 20), g.recorte(11, 22)
    geom = box(a.bounds[0] + 1, b.bounds[1] + 1, b.bounds[2] - 1, a.bounds[3] - 1)
    assert [r.id for r in g.recortes_intersecting(geom)] == [
        g.recorte(i, j).id for i in (10, 11) for j in (20, 21, 22)
    ]


def test_recortes_intersecting_ignores_touching_edge():
    g = _grid()
    a = g.recorte(10, 20)
    # Caixa que só encosta na borda leste do recorte (10, 20): não conta o vizinho.
    geom = box(a.bounds[0] + 1, a.bounds[1] + 1, a.bounds[2], a.bounds[3] - 1)
    assert [r.id for r in g.recortes_intersecting(geom)] == [a.id]


def test_mini_center_is_in_r050c045():
    mini = load_config("configs/aoi.yaml")["mini"]
    g = _grid()
    x, y = Transformer.from_crs("EPSG:4326", g.crs, always_xy=True).transform(
        mini["center_lon"], mini["center_lat"]
    )
    assert g.recorte_at(x, y).id == "r050c045"


@pytest.mark.network
def test_grid_crs_equals_cog_crs():
    bdc = load_config("configs/data.yaml")["bdc"]
    item = Client.open(bdc["stac_url"]).get_collection(bdc["collection"]).get_item(
        "S2-16D_V2_029030_20240625"
    )
    with rasterio.open(item.assets["B04"].href) as ds:
        assert ds.crs == _grid().crs and ds.transform.c == 5686400.0 and ds.transform.f == 8785600.0
        # Ler uma janela evita que o processo fique preso ao sair quando o COG é aberto só pelo
        # cabeçalho (observado no Windows com GDAL 3.12: o Python não encerrava).
        ds.read(1, window=Window(3000, 3000, 224, 224))


@pytest.mark.network
def test_extrema_area_and_recortes():
    ext = load_extrema(load_config("configs/data.yaml"), load_config("configs/aoi.yaml"))
    assert ext.crs == _grid().crs
    assert abs(ext.area.sum() / 1e6 / 244.575 - 1) < 0.02  # Albers é de área igual
    n = len(_grid().recortes_intersecting(ext.union_all()))
    print(f"EXTREMA_RECORTES={n}")
    assert 40 <= n <= 100
