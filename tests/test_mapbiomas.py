"""MapBiomas C11: alinhamento por vizinho mais próximo, alvo de floresta e gravação (sem GEE)."""
import numpy as np
import pytest
import rasterio
import zarr
from rasterio.transform import Affine
from rasterio.warp import transform, transform_bounds

from terrafm_temporal.data.mapbiomas import align_to_recorte, export_extrema, forest_target, write_labels
from terrafm_temporal.data.tiling import Grid
from terrafm_temporal.utils import load_config


def _grid():
    return Grid.from_config(load_config("configs/data.yaml"))


def _write_tif(path, arr, transform, crs):
    with rasterio.open(path, "w", driver="GTiff", height=arr.shape[1], width=arr.shape[2], count=arr.shape[0],
                       dtype=arr.dtype, crs=crs, transform=transform) as dst:
        dst.write(arr)


def test_align_is_nearest_3x3(tmp_path):
    grid = _grid()
    rec = grid.recorte(10, 20)
    # 30 m alinhado à grade: o canto NW do GeoTIFF é o canto NW do recorte; 80 px de 30 m cobrem 2400 m > 2240 m
    classes = np.array([3, 9, 15, 21, 12], np.uint8)
    src_arr = np.random.default_rng(0).choice(classes, size=(2, 80, 80)).astype(np.uint8)
    src = tmp_path / "mb.tif"
    _write_tif(src, src_arr, Affine(30, 0, rec.bounds[0], 0, -30, rec.bounds[3]), grid.crs)

    out = align_to_recorte(src, rec, grid)

    assert out.shape == (2, 224, 224) and out.dtype == np.uint8
    for b in range(2):
        # cada pixel de 30 m vira um bloco 3x3 de pixels de 10 m
        assert (out[b, :3, :3] == src_arr[b, 0, 0]).all()
        assert (out[b, 3:6, :3] == src_arr[b, 1, 0]).all()
        assert (out[b, :3, 3:6] == src_arr[b, 0, 1]).all()
        assert (out[b] == np.repeat(np.repeat(src_arr[b], 3, axis=0), 3, axis=1)[:224, :224]).all()


def test_forest_target_rules():
    assert forest_target(np.array([3, 9, 15, 0, 21], np.uint8)).tolist() == [1, 0, 0, -1, 0]
    assert forest_target(np.array([3], np.uint8)).dtype == np.int8


def test_align_from_epsg4326(tmp_path):
    """O MapBiomas nativo vem em EPSG:4326; fora da cobertura o destino fica em 0 (nodata)."""
    grid = _grid()
    rec = grid.recorte(10, 20)
    w, s, e, n = transform_bounds(grid.crs, "EPSG:4326", *rec.bounds, densify_pts=21)
    pix = 0.00027  # ~30 m
    x0, y0 = w - 0.001, n + 0.001
    width, height = int((e - w + 0.002) / pix) + 2, int((n - s + 0.002) / pix) + 2
    src_arr = np.full((1, height, width), 3, np.uint8)
    src = tmp_path / "mb4326.tif"
    _write_tif(src, src_arr, Affine(pix, 0, x0, 0, -pix, y0), "EPSG:4326")

    out = align_to_recorte(src, rec, grid)

    assert out.shape == (1, 224, 224) and out.dtype == np.uint8
    assert (out == 3).all()


def test_align_from_epsg4326_registration(tmp_path):
    """Registro geográfico 4326 -> Albers: cada pixel do recorte recebe o pixel de origem sob o seu centro.

    A banda 0 guarda a coluna e a banda 1 a linha do pixel de origem, então um deslocamento de
    meio pixel ou uma troca de eixos aparece na conferência dos pixels.
    """
    grid = _grid()
    rec = grid.recorte(10, 20)
    w, s, e, n = transform_bounds(grid.crs, "EPSG:4326", *rec.bounds, densify_pts=21)
    pix = 0.00027  # ~30 m
    x0, y0 = w - 0.001, n + 0.001
    width, height = int((e - w + 0.002) / pix) + 2, int((n - s + 0.002) / pix) + 2
    assert max(width, height) < 256  # cabe em uint8
    rows, cols = np.mgrid[:height, :width]
    src_arr = np.stack([cols, rows]).astype(np.uint8)  # banda 0: coluna; banda 1: linha
    src = tmp_path / "mb4326_rc.tif"
    _write_tif(src, src_arr, Affine(pix, 0, x0, 0, -pix, y0), "EPSG:4326")

    out = align_to_recorte(src, rec, grid)

    x_min, _, _, y_max = rec.bounds
    res = grid.res
    for i, j in [(5, 5), (5, 218), (218, 5), (218, 218), (112, 112), (40, 170)]:
        (lon,), (lat,) = transform(grid.crs, "EPSG:4326", [x_min + (j + 0.5) * res], [y_max - (i + 0.5) * res])
        col, row = int(np.floor((lon - x0) / pix)), int(np.floor((y0 - lat) / pix))
        assert (out[0, i, j], out[1, i, j]) == (col, row), (i, j)
    # a coluna de origem cresce para leste e a linha para o sul
    assert out[0, 112, 5] < out[0, 112, 218] and out[1, 5, 112] < out[1, 218, 112]


def test_align_outside_coverage_is_nodata(tmp_path):
    grid = _grid()
    rec, other = grid.recorte(10, 20), grid.recorte(10, 40)
    src = tmp_path / "mb.tif"
    _write_tif(src, np.full((1, 80, 80), 3, np.uint8), Affine(30, 0, rec.bounds[0], 0, -30, rec.bounds[3]), grid.crs)
    assert (align_to_recorte(src, other, grid) == 0).all()


def test_write_labels_layout(tmp_path):
    arr = np.random.default_rng(1).choice(np.array([0, 3, 9], np.uint8), size=(3, 224, 224)).astype(np.uint8)
    path = tmp_path / "r010c020.zarr"
    write_labels(path, [2017, 2018, 2019], arr, source="asset/x")
    g = zarr.open_group(str(path), mode="r")
    assert g["mb_class"].dtype == np.uint8 and g["mb_class"].shape == (3, 224, 224)
    assert (g["mb_class"][:] == arr).all()
    assert g["year"][:].tolist() == [2017, 2018, 2019]
    assert dict(g.attrs) == {"source": "asset/x", "source_res_m": 30, "note": "nearest 30 m -> 10 m"}
    with pytest.raises(ValueError):
        write_labels(tmp_path / "bad.zarr", [2017], arr)  # 1 ano para 3 camadas


def test_export_returns_existing_without_network(tmp_path):
    out = tmp_path / "x.tif"
    out.write_bytes(b"x")
    # com o arquivo presente, nem o ``import ee`` é necessário
    assert export_extrema(load_config("configs/data.yaml")["mapbiomas"], (0, 0, 1, 1), [2017], out) == out
