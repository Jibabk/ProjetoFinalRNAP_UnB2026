"""Delimitação de bacia pelo MDE em numpy puro (PLANO §3.5)."""
import numpy as np
import pytest

from terrafm_temporal.data.app import load_posses
from terrafm_temporal.data.tiling import Grid
from terrafm_temporal.data.watershed import (
    d8_flow_dir,
    flow_accumulation,
    priority_flood_fill,
    snap_pour_point,
    upstream_mask,
)
from terrafm_temporal.utils import load_config


def _two_valleys(n=21, w=31):             # desce para o sul; vales nas colunas 7 e 23; divisor na coluna 15
    r, c = np.mgrid[0:n, 0:w]
    dem = (n - r) * 1.0 + 0.5 * np.minimum(np.abs(c - 7), np.abs(c - 23)); dem[:, 15] += 10
    return dem


def test_fill_removes_pit():
    dem = _two_valleys(); dem[10, 5] -= 5; f = priority_flood_fill(dem)
    assert (f >= dem).all() and f[10, 5] > dem[10, 5]
    assert (d8_flow_dir(f, 30.0, 30.0)[1:-1, 1:-1] >= 0).all()


def test_upstream_separates_two_basins():
    f = priority_flood_fill(_two_valleys()); assert np.allclose(f, _two_valleys())   # sem depressão, nada muda
    d = d8_flow_dir(f, 30.0, 30.0); acc = flow_accumulation(d)
    out_l, out_r = snap_pour_point(acc, (19, 8), 2), snap_pour_point(acc, (19, 22), 2)
    m_l, m_r = upstream_mask(d, out_l), upstream_mask(d, out_r)
    assert out_l == (20, 7) and out_r == (20, 23)
    assert m_l.sum() == acc[out_l] and m_r.sum() == acc[out_r] and not (m_l & m_r).any()
    assert m_l[:, :15].all() and m_r[:, 16:].all()           # a coluna 15 (divisor) fica de fora da asserção


def test_load_posses_requires_outlet():
    data_cfg, aoi_cfg = load_config("configs/data.yaml"), load_config("configs/aoi.yaml")
    aoi_cfg = {**aoi_cfg, "posses": {**aoi_cfg["posses"], "outlet_lon": None, "outlet_lat": None}}
    with pytest.raises(ValueError, match=r"posses outlet not set \(P4\)"):
        load_posses(data_cfg, aoi_cfg, Grid.from_config(data_cfg))


def test_load_posses_on_synthetic_dem(tmp_path):
    """Vale em V que escoa para o sul, num MDE sintético em EPSG:4326; sem rede."""
    import rasterio
    from rasterio.transform import Affine
    from rasterio.warp import transform
    from shapely.geometry import Point

    lon0, outlet_lat = -46.24, -22.88
    west, north, step = -46.34, -22.74, 0.0003
    w, h = 700, 800
    lon = west + (np.arange(w) + 0.5) * step
    lat = north - (np.arange(h) + 0.5) * step
    # desce para o sul (0,3 m por 30 m) e sobe 0,5 m por 30 m ao se afastar do eixo do vale
    dem = (100.0 + 300.0 * (lat[:, None] + 23.0) + 500.0 * np.abs(lon[None, :] - lon0)).astype("float32")
    path = tmp_path / "dem.tif"
    with rasterio.open(path, "w", driver="GTiff", width=w, height=h, count=1, dtype="float32",
                       crs="EPSG:4326", transform=Affine(step, 0, west, 0, -step, north)) as dst:
        dst.write(dem, 1)

    data_cfg, aoi_cfg = load_config("configs/data.yaml"), load_config("configs/aoi.yaml")
    data_cfg = {**data_cfg, "dem": {**data_cfg["dem"], "url": str(path)}}
    aoi_cfg = {**aoi_cfg, "posses": {**aoi_cfg["posses"], "outlet_lon": lon0, "outlet_lat": outlet_lat}}
    grid = Grid.from_config(data_cfg)

    gdf = load_posses(data_cfg, aoi_cfg, grid)
    assert len(gdf) == 1 and gdf.crs == grid.crs and gdf.geometry.iloc[0].geom_type == "Polygon"
    assert gdf.area_ha.iloc[0] > 100
    assert gdf.geometry.iloc[0].area / 1e4 == pytest.approx(gdf.area_ha.iloc[0])
    (x,), (y,) = transform("EPSG:4326", grid.crs, [lon0], [outlet_lat])
    minx, miny, maxx, maxy = gdf.geometry.iloc[0].bounds
    assert gdf.geometry.iloc[0].buffer(40).contains(Point(x, y))
    assert abs(miny - y) < 100                       # o exutório fica no sul da bacia


def test_mask_polygon_keeps_diagonal_cell():
    """Célula ligada ao corpo só pela diagonal (conectividade D8) entra no polígono, que fica válido."""
    from rasterio.transform import Affine

    from terrafm_temporal.data.app import _mask_polygon

    mask = np.zeros((6, 6), dtype=bool)
    mask[1:4, 1:4] = True
    mask[4, 4] = True                      # toca o corpo só no canto (3,3)-(4,4)
    geom = _mask_polygon(mask, Affine(30.0, 0, 0.0, 0, -30.0, 180.0))
    assert geom.is_valid
    assert abs(geom.area - mask.sum() * 30.0 * 30.0) < 1e-6
