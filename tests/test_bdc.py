"""Leitura do BDC, máscara de validade, doy e cubo Zarr (PLANO §3.2)."""
from datetime import date

import numpy as np
import pystac
import pytest
import rasterio
import zarr
from rasterio.transform import Affine
from rasterio.windows import Window
from pystac_client import Client

from terrafm_temporal.data.bdc import (
    clip_small_negative_dn,
    create_cube,
    doy_from_provenance,
    group_by_date,
    read_mosaic,
    search_items,
    to_dn_uint16,
    valid_mask,
    write_date,
)
from terrafm_temporal.data.tiling import Grid
from terrafm_temporal.utils import load_config

MINI_ITEM_ID = "S2-16D_V2_029030_20240625"
EAST_ITEM_ID = "S2-16D_V2_030030_20240625"
# GeoTIFFs sintéticos sem CRS reproduzem de propósito os COGs do BDC sem georreferência; o aviso é esperado.
NOGEO_OK = pytest.mark.filterwarnings("ignore:Dataset has no geotransform:rasterio.errors.NotGeoreferencedWarning")


def _cfgs():
    data_cfg = load_config("configs/data.yaml")
    return data_cfg, data_cfg["bdc"], Grid.from_config(data_cfg)


# --- sintéticos ---------------------------------------------------------------


def test_to_dn_uint16_casts_int16():
    out = to_dn_uint16(np.array([0, 1, 10000], np.int16))
    assert out.dtype == np.uint16 and out.tolist() == [0, 1, 10000]


def test_to_dn_uint16_accepts_uint16():
    out = to_dn_uint16(np.array([0, 65535], np.uint16))
    assert out.dtype == np.uint16 and out.tolist() == [0, 65535]


def test_to_dn_uint16_rejects_negative():
    with pytest.raises(ValueError, match="negative"):
        to_dn_uint16(np.array([5, -1], np.int16))


def test_to_dn_uint16_rejects_float():
    with pytest.raises(TypeError):
        to_dn_uint16(np.zeros(3, np.float32))


def test_to_dn_uint16_accepts_promoted_int32():
    """int16 + uint16 promove para int32 na leitura do mosaico; o valor decide, não o dtype."""
    out = to_dn_uint16(np.array([0, 10000, 40000, 65535], np.int32))
    assert out.dtype == np.uint16 and out.tolist() == [0, 10000, 40000, 65535]


@pytest.mark.parametrize("dtype", [np.int32, np.int64, np.uint8, np.uint32, np.uint64])
def test_to_dn_uint16_accepts_any_integer_dtype(dtype):
    out = to_dn_uint16(np.array([0, 7, 255], dtype))
    assert out.dtype == np.uint16 and out.tolist() == [0, 7, 255]


def test_to_dn_uint16_rejects_negative_in_wider_dtype():
    with pytest.raises(ValueError, match="negative DN"):
        to_dn_uint16(np.array([5, -1], np.int32))


@pytest.mark.parametrize("dtype", [np.int32, np.uint32, np.int64])
def test_to_dn_uint16_rejects_above_65535(dtype):
    with pytest.raises(ValueError, match="65535"):
        to_dn_uint16(np.array([1, 65536], dtype))


@pytest.mark.parametrize("dtype", [np.int16, np.int32])
def test_clip_small_negative_dn_turns_negatives_into_one(dtype):
    a = np.array([[-1000, -5], [0, 7]], dtype)
    out, n, lo = clip_small_negative_dn(a, -1000)
    assert out.dtype == dtype and out.tolist() == [[1, 1], [0, 7]]  # o 0 (nodata) não muda
    assert (n, lo) == (2, -1000)
    assert a.tolist() == [[-1000, -5], [0, 7]]  # a entrada não é alterada
    assert to_dn_uint16(out).tolist() == [[1, 1], [0, 7]]


def test_clip_small_negative_dn_without_negatives_reports_zero():
    a = np.array([0, 3, 9000], np.int16)
    out, n, lo = clip_small_negative_dn(a, -1000)
    assert out.tolist() == [0, 3, 9000] and (n, lo) == (0, 0)


def test_clip_small_negative_dn_leaves_values_below_limit_to_the_cast():
    out, n, lo = clip_small_negative_dn(np.array([-1001, -5], np.int16), -1000)
    assert (n, lo) == (1, -5) and out.tolist() == [-1001, 1]
    with pytest.raises(ValueError, match="negative DN"):
        to_dn_uint16(out)


def test_clip_small_negative_dn_rejects_float_and_positive_limit():
    with pytest.raises(TypeError):
        clip_small_negative_dn(np.zeros(3, np.float32), -1000)
    with pytest.raises(ValueError, match="clip_min"):
        clip_small_negative_dn(np.zeros(3, np.int16), 5)


def test_clipped_pixel_stays_valid():
    """O 1 do recorte não cai na regra de nodata = 0 (bandas > 0)."""
    bands = np.stack([clip_small_negative_dn(np.full((2, 2), -5, np.int16), -1000)[0] for _ in range(12)])
    ok = valid_mask(to_dn_uint16(bands), np.full((2, 2), 4, np.uint8), np.ones((2, 2), np.uint8), [0, 1, 3, 8, 9, 10])
    assert ok.all()


def test_valid_mask_rules():
    bands = np.full((12, 1, 6), 100, np.uint16)
    bands[3, 0, 5] = 0
    scl = np.array([[4, 8, 4, 0, 5, 4]], np.uint8)
    clear = np.array([[1, 1, 0, 1, 2, 1]], np.uint8)
    assert valid_mask(bands, scl, clear, [0, 1, 3, 8, 9, 10]).tolist() == [
        [True, False, False, False, True, False]
    ]


def test_valid_mask_accepts_promoted_dtypes():
    """SCL e CLEAROB chegam promovidos (int16) quando os tiles diferem em dtype."""
    bands = np.full((12, 1, 6), 100, np.uint16)
    bands[3, 0, 5] = 0
    scl = np.array([[4, 8, 4, 0, 5, 4]], np.int16)
    clear = np.array([[1, 1, 0, 1, 2, 1]], np.int16)
    assert valid_mask(bands, scl, clear, [0, 1, 3, 8, 9, 10]).tolist() == [
        [True, False, False, False, True, False]
    ]


@pytest.mark.parametrize("dtype", [np.int32, np.uint32, np.int64, np.uint16])
def test_doy_from_provenance_wider_dtype_does_not_wrap(dtype):
    """65537 virado para int16 daria 1: o intervalo é checado antes do cast."""
    values = [1, 366, 367, 65535]
    if np.dtype(dtype).kind == "i":
        values += [-1, -65535]
    if np.dtype(dtype).itemsize > 2:
        values += [65537]
    out = doy_from_provenance(np.array(values, dtype))
    expected = [v if 1 <= v <= 366 else -1 for v in values]
    assert out.dtype == np.int16 and out.tolist() == expected


def test_doy_from_provenance_nodata():
    out = doy_from_provenance(np.array([-1, 0, 1, 181, 366, 367], np.int16))
    assert out.dtype == np.int16 and out.tolist() == [-1, -1, 1, 181, 366, -1]


def test_cube_create_and_resume(tmp_path):
    d = [date(2024, 1, 1), date(2024, 1, 17), date(2024, 2, 2)]
    p = tmp_path / "r000c000.zarr"
    g = create_cube(p, d, 224)
    assert g["x"].shape == (3, 12, 224, 224) and g["x"].dtype == np.uint16
    assert g["x"].chunks == (1, 12, 224, 224)
    assert g["valid"].dtype == np.bool_ and g["doy"].dtype == np.int16
    assert g["date"].dtype == np.int32 and g["done"].dtype == np.bool_
    x = np.full((12, 224, 224), 7, np.uint16)
    write_date(g, 1, x, np.ones((224, 224), bool), np.full((224, 224), 20, np.int16))
    g2 = create_cube(p, d, 224)
    assert g2["done"][:].tolist() == [False, True, False]
    assert (g2["x"][1] == 7).all() and (g2["doy"][0] == -1).all()
    assert g2["valid"][1].all() and not g2["valid"][0].any()
    assert g2["date"][:].tolist() == [np.datetime64(v, "D").astype(int) for v in d]
    with pytest.raises(ValueError):
        create_cube(p, d[:2], 224)


def test_cube_recreated_when_creation_was_interrupted(tmp_path):
    """Processo morto depois de criar o grupo e antes de gravar ``date``: a nova rodada recria o cubo."""
    d = [date(2024, 1, 1), date(2024, 1, 17)]
    p = tmp_path / "a.zarr"
    g = create_cube(p, d, 224)
    g["date"][:] = 0  # estado de uma criação interrompida: eixo do tempo ainda não gravado
    g2 = create_cube(p, d, 224)
    assert g2["date"][:].tolist() == [np.datetime64(v, "D").astype(int) for v in d]
    assert not g2["done"][:].any()
    p2 = tmp_path / "b.zarr"
    zarr.open_group(str(p2), mode="w").create_array("x", shape=(2, 12, 224, 224), dtype=np.uint16)  # sem 'date'
    assert create_cube(p2, d, 224)["date"][:].tolist() == g2["date"][:].tolist()
    p3 = tmp_path / "c.zarr"
    p3.mkdir()  # pasta vazia: morreu antes de o Zarr escrever o grupo
    assert create_cube(p3, d, 224)["done"].shape == (2,)


def test_cube_rejects_other_size(tmp_path):
    d = [date(2024, 1, 1)]
    create_cube(tmp_path / "a.zarr", d, 224)
    with pytest.raises(ValueError):
        create_cube(tmp_path / "a.zarr", d, 112)


def test_write_date_marks_done_last(tmp_path):
    g = create_cube(tmp_path / "a.zarr", [date(2024, 1, 1), date(2024, 1, 17)], 224)
    bad_x = np.zeros((12, 224, 224), np.uint16)
    with pytest.raises(Exception):  # doy com forma errada: nada pode ficar marcado como feito
        write_date(g, 0, bad_x, np.ones((224, 224), bool), np.zeros((10, 10), np.int16))
    assert g["done"][:].tolist() == [False, False]


def _write_tif(path, arr, x0, y_top, res, crs, dtype="int16"):
    with rasterio.open(
        path, "w", driver="GTiff", height=arr.shape[0], width=arr.shape[1], count=1,
        dtype=dtype, crs=crs, transform=Affine(res, 0, x0, 0, -res, y_top),
    ) as dst:
        dst.write(arr.astype(dtype), 1)


def test_read_mosaic_offsets(tmp_path):
    _, _, grid = _cfgs()
    res = grid.res
    x0, y_top = grid.origin_x, grid.origin_y
    # dois tiles vizinhos de 100x100 px: valores 1 (oeste) e 2 (leste); abaixo de y_top-1000 não há cobertura
    west, east = tmp_path / "w.tif", tmp_path / "e.tif"
    _write_tif(west, np.full((100, 100), 1, np.int16), x0, y_top, res, grid.crs)
    _write_tif(east, np.full((100, 100), 2, np.int16), x0 + 1000, y_top, res, grid.crs)
    # janela de 60x100 px que invade 10 px à esquerda da origem e 20 px acima do topo (sem cobertura)
    bounds = (x0 - 100, y_top - 800, x0 + 500, y_top + 200)
    out = read_mosaic([str(west), str(east)], bounds, grid, fill=0)
    assert out.dtype == np.int16 and out.shape == (100, 60)
    assert (out[:20] == 0).all()  # faixa acima do topo
    assert (out[:, :10] == 0).all()  # faixa à esquerda da origem
    assert (out[20:, 10:] == 1).all()  # só o tile oeste cobre x0..x0+500

    # janela atravessando a fronteira comum (x0+1000): metade 1, metade 2
    b2 = (x0 + 800, y_top - 500, x0 + 1200, y_top - 300)
    out2 = read_mosaic([str(west), str(east)], b2, grid, fill=-9)
    assert out2.shape == (20, 40)
    assert (out2[:, :20] == 1).all() and (out2[:, 20:] == 2).all()

    # faixa sem cobertura embaixo: fill, sem 'vazar' valores
    b3 = (x0 + 800, y_top - 1100, x0 + 1200, y_top - 900)
    out3 = read_mosaic([str(west), str(east)], b3, grid, fill=-9)
    assert (out3[:10, :20] == 1).all() and (out3[:10, 20:] == 2).all()
    assert (out3[10:] == -9).all()

    # bounds totalmente fora: tudo fill, mas o dtype é o dos COGs
    out4 = read_mosaic([str(west)], (x0 + 5000, y_top - 500, x0 + 5100, y_top - 400), grid, fill=-1)
    assert out4.dtype == np.int16 and (out4 == -1).all() and out4.shape == (10, 10)


def _bounds_100(grid):
    return (grid.origin_x, grid.origin_y - 1000, grid.origin_x + 2000, grid.origin_y)  # 100x200 px


def test_read_mosaic_promotes_int16_uint8_to_int16(tmp_path):
    _, _, grid = _cfgs()
    a, b = tmp_path / "a.tif", tmp_path / "b.tif"
    _write_tif(a, np.full((100, 100), 4, np.int16), grid.origin_x, grid.origin_y, grid.res, grid.crs, "int16")
    _write_tif(b, np.full((100, 100), 255, np.uint8), grid.origin_x + 1000, grid.origin_y, grid.res, grid.crs, "uint8")
    out = read_mosaic([str(a), str(b)], _bounds_100(grid), grid, fill=-1)
    assert out.dtype == np.int16 and out.shape == (100, 200)
    assert (out[:, :100] == 4).all() and (out[:, 100:] == 255).all()


def test_read_mosaic_promotes_int16_uint16_to_int32_preserving_values(tmp_path):
    _, _, grid = _cfgs()
    a, b = tmp_path / "a.tif", tmp_path / "b.tif"
    _write_tif(a, np.full((100, 100), 32000, np.int16), grid.origin_x, grid.origin_y, grid.res, grid.crs, "int16")
    _write_tif(b, np.full((100, 100), 40000, np.uint16), grid.origin_x + 1000, grid.origin_y, grid.res, grid.crs, "uint16")
    out = read_mosaic([str(b), str(a)], _bounds_100(grid), grid, fill=0)  # a ordem dos hrefs não muda o dtype
    assert out.dtype == np.int32
    assert (out[:, :100] == 32000).all() and (out[:, 100:] == 40000).all()


def test_read_mosaic_dtype_does_not_depend_on_window(tmp_path):
    """O dtype comum inclui os COGs que não intersectam a janela: o resultado é consistente entre janelas."""
    _, _, grid = _cfgs()
    a, b = tmp_path / "a.tif", tmp_path / "b.tif"
    _write_tif(a, np.full((100, 100), 5, np.int16), grid.origin_x, grid.origin_y, grid.res, grid.crs, "int16")
    _write_tif(b, np.full((100, 100), 6, np.uint16), grid.origin_x + 1000, grid.origin_y, grid.res, grid.crs, "uint16")
    only_a = (grid.origin_x, grid.origin_y - 500, grid.origin_x + 500, grid.origin_y)  # b não intersecta
    out = read_mosaic([str(a), str(b)], only_a, grid, fill=0)
    assert out.dtype == np.int32 and (out == 5).all()


def test_read_mosaic_same_dtype_unchanged(tmp_path):
    _, _, grid = _cfgs()
    a = tmp_path / "a.tif"
    _write_tif(a, np.full((100, 100), 9, np.uint16), grid.origin_x, grid.origin_y, grid.res, grid.crs, "uint16")
    out = read_mosaic([str(a)], (grid.origin_x, grid.origin_y - 500, grid.origin_x + 500, grid.origin_y), grid, fill=0)
    assert out.dtype == np.uint16


def test_read_mosaic_rejects_lossy_promotion(tmp_path):
    """uint64 + int16 só cabe em float64, que perde inteiros grandes: ValueError com o href."""
    _, _, grid = _cfgs()
    a, b = tmp_path / "a.tif", tmp_path / "b.tif"
    _write_tif(a, np.ones((100, 100)), grid.origin_x, grid.origin_y, grid.res, grid.crs, "int16")
    try:
        _write_tif(b, np.ones((100, 100)), grid.origin_x + 1000, grid.origin_y, grid.res, grid.crs, "uint64")
    except Exception:
        pytest.skip("this GDAL cannot write uint64 GeoTIFFs; covered by test_common_dtype_rejects_float_promotion")
    with pytest.raises(ValueError, match="mixed dtype") as exc:
        read_mosaic([str(a), str(b)], _bounds_100(grid), grid, fill=0)
    assert "b.tif" in str(exc.value) or "a.tif" in str(exc.value)


def test_common_dtype_rejects_float_promotion():
    from terrafm_temporal.data.bdc import _common_int_dtype

    assert _common_int_dtype([np.dtype("int16"), np.dtype("uint8")], ["h1", "h2"]) == np.int16
    assert _common_int_dtype([np.dtype("int16"), np.dtype("uint16")], ["h1", "h2"]) == np.int32
    with pytest.raises(ValueError, match="mixed dtype") as exc:
        _common_int_dtype([np.dtype("int16"), np.dtype("uint64")], ["h1", "h2"])
    assert "h2" in str(exc.value)
    with pytest.raises(ValueError, match="mixed dtype"):
        _common_int_dtype([np.dtype("int16"), np.dtype("float32")], ["h1", "h2"])


def test_read_mosaic_rejects_fill_not_representable(tmp_path):
    _, _, grid = _cfgs()
    a = tmp_path / "a.tif"
    _write_tif(a, np.ones((100, 100)), grid.origin_x, grid.origin_y, grid.res, grid.crs, "uint16")
    with pytest.raises(ValueError, match="fill"):
        read_mosaic([str(a)], _bounds_100(grid), grid, fill=-1)
    b = tmp_path / "b.tif"
    _write_tif(b, np.ones((100, 100)), grid.origin_x, grid.origin_y, grid.res, grid.crs, "uint8")
    with pytest.raises(ValueError, match="fill"):
        read_mosaic([str(b)], _bounds_100(grid), grid, fill=256)


def test_read_mosaic_rejects_other_resolution(tmp_path):
    _, _, grid = _cfgs()
    a = tmp_path / "a.tif"
    _write_tif(a, np.ones((100, 100)), grid.origin_x, grid.origin_y, 20.0, grid.crs)
    with pytest.raises(ValueError, match="resolution"):
        read_mosaic([str(a)], (grid.origin_x, grid.origin_y - 100, grid.origin_x + 100, grid.origin_y), grid, 0)


# --- COG sem georreferência (crs=None): herda do irmão do mesmo item ---------------------------


def _write_nogeo(path, arr, dtype="int16"):
    """COG como o do BDC em 2017-06-10: sem CRS e com a transformação identidade (resolução 1)."""
    with rasterio.open(path, "w", driver="GTiff", height=arr.shape[0], width=arr.shape[1], count=1,
                       dtype=dtype) as dst:
        dst.write(arr.astype(dtype), 1)


def _nogeo_setup(tmp_path, grid, broken_shape=(100, 100)):
    """Tile oeste normal (valor 1), tile leste sem CRS (valor 7) e o irmão georreferenciado do leste."""
    west, east_bad, east_sib = tmp_path / "w.tif", tmp_path / "e_bad.tif", tmp_path / "e_sib.tif"
    _write_tif(west, np.full((100, 100), 1, np.int16), grid.origin_x, grid.origin_y, grid.res, grid.crs)
    _write_nogeo(east_bad, np.full(broken_shape, 7, np.int16))
    _write_tif(east_sib, np.full((100, 100), 99, np.int16), grid.origin_x + 1000, grid.origin_y, grid.res, grid.crs)
    return west, east_bad, east_sib


@NOGEO_OK
def test_read_mosaic_inherits_georef_from_sibling(tmp_path):
    _, _, grid = _cfgs()
    west, east_bad, east_sib = _nogeo_setup(tmp_path, grid)
    seen = []
    out = read_mosaic([str(west), str(east_bad)], _bounds_100(grid), grid, fill=0,
                      siblings=lambda h: [str(east_sib)] if h == str(east_bad) else [], on_nogeo=seen.append)
    assert out.dtype == np.int16 and out.shape == (100, 200)
    assert (out[:, :100] == 1).all() and (out[:, 100:] == 7).all()  # 7 (não 99) no deslocamento do irmão
    assert seen == [str(east_bad)]  # só o COG quebrado é reportado

    # janela que corta o COG sem CRS no meio: lê por janela, com o deslocamento herdado
    b = (grid.origin_x + 800, grid.origin_y - 500, grid.origin_x + 1200, grid.origin_y - 300)
    out2 = read_mosaic([str(west), str(east_bad)], b, grid, fill=0, siblings=lambda h: [str(east_sib)])
    assert (out2[:, :20] == 1).all() and (out2[:, 20:] == 7).all()


@NOGEO_OK
def test_read_mosaic_nogeo_uses_first_sibling_with_crs(tmp_path):
    """Irmão sem CRS é pulado; vale o primeiro que tem CRS, na ordem dada."""
    _, _, grid = _cfgs()
    _, east_bad, east_sib = _nogeo_setup(tmp_path, grid)
    other_bad = tmp_path / "other_bad.tif"
    _write_nogeo(other_bad, np.zeros((100, 100), np.int16))
    out = read_mosaic([str(east_bad)], _bounds_100(grid), grid, fill=0, siblings=lambda h: [str(other_bad), str(east_sib)])
    assert (out[:, 100:] == 7).all() and (out[:, :100] == 0).all()


@NOGEO_OK
def test_read_mosaic_nogeo_without_fallback_raises(tmp_path):
    _, _, grid = _cfgs()
    _, east_bad, _ = _nogeo_setup(tmp_path, grid)
    with pytest.raises(ValueError, match="no georeference") as exc:
        read_mosaic([str(east_bad)], _bounds_100(grid), grid, fill=0)
    assert "e_bad.tif" in str(exc.value)


@NOGEO_OK
def test_read_mosaic_nogeo_rejects_other_size(tmp_path):
    _, _, grid = _cfgs()
    _, east_bad, east_sib = _nogeo_setup(tmp_path, grid, broken_shape=(100, 90))
    with pytest.raises(ValueError, match="size"):
        read_mosaic([str(east_bad)], _bounds_100(grid), grid, fill=0, siblings=lambda h: [str(east_sib)])


@NOGEO_OK
def test_read_mosaic_nogeo_without_valid_sibling_raises(tmp_path):
    _, _, grid = _cfgs()
    _, east_bad, _ = _nogeo_setup(tmp_path, grid)
    other_bad = tmp_path / "other_bad.tif"
    _write_nogeo(other_bad, np.zeros((100, 100), np.int16))
    for sibs in ([], [str(other_bad)]):
        with pytest.raises(ValueError, match="no georeferenced sibling"):
            read_mosaic([str(east_bad)], _bounds_100(grid), grid, fill=0, siblings=lambda h, s=sibs: s)


@NOGEO_OK
def test_read_mosaic_nogeo_rejects_invalid_sibling(tmp_path):
    """O irmão herdado também passa pelas checagens de CRS e de resolução."""
    _, _, grid = _cfgs()
    _, east_bad, _ = _nogeo_setup(tmp_path, grid)
    wrong_crs, wrong_res = tmp_path / "wrong_crs.tif", tmp_path / "wrong_res.tif"
    _write_tif(wrong_crs, np.ones((100, 100)), 300000.0, 7000000.0, grid.res, "EPSG:31983")
    _write_tif(wrong_res, np.ones((100, 100)), grid.origin_x, grid.origin_y, 20.0, grid.crs)
    with pytest.raises(ValueError, match="unexpected CRS"):
        read_mosaic([str(east_bad)], _bounds_100(grid), grid, fill=0, siblings=lambda h: [str(wrong_crs)])
    with pytest.raises(ValueError, match="unexpected resolution"):
        read_mosaic([str(east_bad)], _bounds_100(grid), grid, fill=0, siblings=lambda h: [str(wrong_res)])


def test_read_mosaic_accepts_epsg_10857_equivalent_of_grid_wkt(tmp_path):
    """O WKT da grade e ``EPSG:10857`` (como o GDAL descreve os COGs do BDC) são o mesmo CRS."""
    _, _, grid = _cfgs()
    a = tmp_path / "a.tif"
    _write_tif(a, np.full((100, 100), 3, np.int16), grid.origin_x, grid.origin_y, grid.res, "EPSG:10857")
    out = read_mosaic([str(a)], _bounds_100(grid), grid, fill=0)
    assert (out[:, :100] == 3).all()


@NOGEO_OK
def test_read_mosaic_rejects_other_crs_with_crs_present(tmp_path):
    """CRS presente mas diferente nunca aciona o fallback: erro, mesmo com ``siblings`` dado."""
    _, _, grid = _cfgs()
    _, _, east_sib = _nogeo_setup(tmp_path, grid)
    a = tmp_path / "a.tif"
    _write_tif(a, np.ones((100, 100)), 300000.0, 7000000.0, grid.res, "EPSG:31983")
    seen = []
    with pytest.raises(ValueError, match="unexpected CRS"):
        read_mosaic([str(a)], _bounds_100(grid), grid, fill=0, siblings=lambda h: [str(east_sib)], on_nogeo=seen.append)
    assert seen == []


@NOGEO_OK
def test_read_mosaic_rejects_other_resolution_with_crs_present_despite_fallback(tmp_path):
    _, _, grid = _cfgs()
    _, _, east_sib = _nogeo_setup(tmp_path, grid)
    a = tmp_path / "a.tif"
    _write_tif(a, np.ones((100, 100)), grid.origin_x, grid.origin_y, 20.0, grid.crs)
    with pytest.raises(ValueError, match="unexpected resolution"):
        read_mosaic([str(a)], _bounds_100(grid), grid, fill=0, siblings=lambda h: [str(east_sib)])


def test_group_by_date_splits_id():
    def item(i):
        return pystac.Item(i, None, None, datetime=None, properties={"start_datetime": "2024-06-25T00:00:00Z",
                                                                       "end_datetime": "2024-07-10T00:00:00Z"})

    items = [item("S2-16D_V2_029030_20240625"), item("S2-16D_V2_030030_20240625"), item("S2-16D_V2_029030_20240711")]
    g = group_by_date(items)
    assert sorted(g) == [date(2024, 6, 25), date(2024, 7, 11)]
    assert sorted(g[date(2024, 6, 25)]) == ["029030", "030030"]
    assert g[date(2024, 7, 11)]["029030"].id == "S2-16D_V2_029030_20240711"


def test_group_by_date_rejects_unexpected_id():
    with pytest.raises(ValueError):
        group_by_date([pystac.Item("outro_id", None, None, datetime=None,
                                   properties={"start_datetime": "2024-06-25T00:00:00Z",
                                               "end_datetime": "2024-07-10T00:00:00Z"})])


# --- rede ---------------------------------------------------------------------


def _item(item_id):
    _, bdc, _ = _cfgs()
    return Client.open(bdc["stac_url"]).get_collection(bdc["collection"]).get_item(item_id)


@pytest.mark.network
def test_search_items_finds_mini_tile():
    _, bdc, _ = _cfgs()
    mini = load_config("configs/aoi.yaml")["mini"]
    lon, lat = mini["center_lon"], mini["center_lat"]
    items = search_items(bdc, (lon - 0.001, lat - 0.001, lon + 0.001, lat + 0.001), "2024-06-25", "2024-06-26")
    assert MINI_ITEM_ID in {it.id for it in items}
    assert date(2024, 6, 25) in group_by_date(items)


@pytest.mark.network
def test_raw_cog_dtypes():
    _, bdc, _ = _cfgs()
    item = _item(MINI_ITEM_ID)
    with rasterio.Env(**bdc["gdal_env"]):
        def meta(name):
            with rasterio.open(item.assets[name].href) as s:
                return s.dtypes[0], s.nodata

        assert meta("B04") == ("int16", 0)
        assert meta("PROVENANCE") == ("int16", -1)
        assert meta("SCL")[0] == "uint8"
        assert meta("CLEAROB")[0] == "uint8"


@pytest.mark.network
def test_mosaic_across_tiles_matches_direct_reads():
    _, bdc, grid = _cfgs()
    x_mid, y_top = 5792000.0, 8735600.0
    bounds = (x_mid - 1120, y_top - 2240, x_mid + 1120, y_top)
    west = _item(MINI_ITEM_ID).assets["B04"].href
    east = _item(EAST_ITEM_ID).assets["B04"].href
    with rasterio.Env(**bdc["gdal_env"]):
        mosaic = read_mosaic([west, east], bounds, grid, fill=0)

        def direct(href, xmin, xmax):
            with rasterio.open(href) as s:
                c0 = round((xmin - s.transform.c) / grid.res)
                r0 = round((s.transform.f - y_top) / grid.res)
                w = round((xmax - xmin) / grid.res)
                return s.read(1, window=Window(c0, r0, w, 224))

        expected = np.concatenate([direct(west, x_mid - 1120, x_mid), direct(east, x_mid, x_mid + 1120)], axis=1)
    assert mosaic.shape == (224, 224) and mosaic.dtype == np.int16
    assert (mosaic == expected).all() and (mosaic > 0).any()


@pytest.mark.network
def test_doy_within_composite():
    _, bdc, grid = _cfgs()
    rec = grid.recorte(50, 45)
    item = _item(MINI_ITEM_ID)
    with rasterio.Env(**bdc["gdal_env"]):
        prov = read_mosaic([item.assets["PROVENANCE"].href], rec.bounds, grid, fill=-1)
    doy = doy_from_provenance(prov)
    valid_doy = doy[doy != -1]
    assert doy.shape == (224, 224) and valid_doy.size > 0
    assert valid_doy.min() >= 177 and valid_doy.max() <= 192  # 25/06 a 10/07
