"""Download retomável do BDC para cubos Zarr e marco C1 (PLANO §3.2 e §7)."""
import importlib.util
from datetime import date

import numpy as np
import pystac
import pytest
import rasterio
import torch
import zarr
from rasterio.transform import Affine

from terrafm_temporal.data.bdc import create_cube, write_date
from terrafm_temporal.data.tiling import Grid
from terrafm_temporal.utils import load_config, repo_path

_spec = importlib.util.spec_from_file_location("dl", repo_path("scripts/01_download_bdc.py"))
dl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dl)

ARGS = ["--aoi", "mini", "--start", "2024-06-25", "--end", "2024-07-10"]
# GeoTIFFs sintéticos sem CRS reproduzem de propósito os COGs do BDC sem georreferência; o aviso é esperado.
NOGEO_OK = pytest.mark.filterwarnings("ignore:Dataset has no geotransform:rasterio.errors.NotGeoreferencedWarning")


# --- sintético ----------------------------------------------------------------


def _fake_item(item_id, data_cfg):
    item = pystac.Item(item_id, None, None, datetime=None,
                       properties={"start_datetime": "2024-06-25T00:00:00Z", "end_datetime": "2024-07-10T00:00:00Z"})
    for name in data_cfg["bdc"]["bands"] + data_cfg["bdc"]["aux"]:
        item.add_asset(name, pystac.Asset(href=f"mem://{item_id}/{name}.tif"))
    return item


def test_download_writes_only_pending_recortes(tmp_path, monkeypatch, capsys):
    data_cfg = load_config("configs/data.yaml")
    grid = Grid.from_config(data_cfg)
    ra, rb = grid.recorte(50, 45), grid.recorte(50, 46)  # vizinhos: a caixa da união tem 224x448 px
    day = date(2024, 6, 25)
    by_date = {day: {"029030": _fake_item("S2-16D_V2_029030_20240625", data_cfg)}}
    reads = []

    def fake_read_mosaic(hrefs, bounds, g, fill, **_kw):
        # valor determinado pela posição absoluta do pixel, para conferir o deslocamento de cada recorte
        reads.append((hrefs[0].rsplit("/", 1)[1], bounds))
        h, w = round((bounds[3] - bounds[1]) / g.res), round((bounds[2] - bounds[0]) / g.res)
        c0, r0 = round((bounds[0] - g.origin_x) / g.res), round((g.origin_y - bounds[3]) / g.res)
        pos = (np.arange(c0, c0 + w)[None, :] * 3 + np.arange(r0, r0 + h)[:, None] * 5) % 9000 + 1
        name = hrefs[0].rsplit("/", 1)[1]
        if name == "SCL.tif":
            return np.full((h, w), 4, np.uint8)
        if name == "CLEAROB.tif":
            return np.ones((h, w), np.uint8)
        if name == "PROVENANCE.tif":
            return np.full((h, w), 180, np.int16)
        return pos.astype(np.int16)

    monkeypatch.setattr(dl, "read_mosaic", fake_read_mosaic)

    # o recorte A já tem a data feita (marcador 7); o B não
    ga = create_cube(tmp_path / f"{ra.id}.zarr", [day], 224)
    write_date(ga, 0, np.full((12, 224, 224), 7, np.uint16), np.ones((224, 224), bool), np.full((224, 224), 1, np.int16))

    assert dl.download([ra, rb], by_date, tmp_path, data_cfg, grid) == 1
    out = capsys.readouterr().out
    assert "DATE 2024-06-25 recortes=1 " in out

    ga, gb = zarr.open_group(tmp_path / f"{ra.id}.zarr", mode="r"), zarr.open_group(tmp_path / f"{rb.id}.zarr", mode="r")
    assert (ga["x"][0] == 7).all() and (ga["doy"][0] == 1).all()  # A não foi regravado
    assert gb["done"][:].all() and gb["x"].dtype == np.uint16
    c0, r0 = round((rb.bounds[0] - grid.origin_x) / grid.res), round((grid.origin_y - rb.bounds[3]) / grid.res)
    expected = (np.arange(c0, c0 + 224)[None, :] * 3 + np.arange(r0, r0 + 224)[:, None] * 5) % 9000 + 1
    assert (gb["x"][0, 5] == expected).all()
    assert gb["valid"][0].all() and (gb["doy"][0] == 180).all()
    assert "TOTALOB.tif" not in {n for n, _ in reads}
    assert len(reads) == 15  # 12 bandas + SCL + CLEAROB + PROVENANCE, cada uma lida uma vez
    assert all(b == (rb.bounds[0], rb.bounds[1], rb.bounds[2], rb.bounds[3]) for _, b in reads)  # só a caixa pendente


@pytest.mark.parametrize("pair", [((50, 45), (51, 46)), ((50, 46), (51, 45))])
def test_download_union_box_offsets_with_all_pending(tmp_path, monkeypatch, pair):
    """Dois recortes pendentes em diagonal: a fatia de cada um usa deslocamentos c0 e r0 não nulos."""
    data_cfg = load_config("configs/data.yaml")
    grid = Grid.from_config(data_cfg)
    recortes = [grid.recorte(*rc) for rc in pair]
    by_date = {date(2024, 6, 25): {"029030": _fake_item("S2-16D_V2_029030_20240625", data_cfg)}}
    reads = []

    def fake_read_mosaic(hrefs, bounds, g, fill, **_kw):
        name = hrefs[0].rsplit("/", 1)[1]
        reads.append((name, bounds))
        h, w = round((bounds[3] - bounds[1]) / g.res), round((bounds[2] - bounds[0]) / g.res)
        c0, r0 = round((bounds[0] - g.origin_x) / g.res), round((g.origin_y - bounds[3]) / g.res)
        pos = (np.arange(c0, c0 + w)[None, :] * 3 + np.arange(r0, r0 + h)[:, None] * 5) % 9000 + 1
        if name == "SCL.tif":
            return np.full((h, w), 4, np.uint8)
        if name == "CLEAROB.tif":
            return np.ones((h, w), np.uint8)
        if name == "PROVENANCE.tif":
            return np.full((h, w), 180, np.int16)
        return pos.astype(np.int16)

    monkeypatch.setattr(dl, "read_mosaic", fake_read_mosaic)
    assert dl.download(recortes, by_date, tmp_path, data_cfg, grid) == 1

    union = dl._union_bounds(recortes)
    assert round((union[2] - union[0]) / grid.res) == 448 and round((union[3] - union[1]) / grid.res) == 448
    assert len(reads) == 15 and all(b == union for _, b in reads)  # uma leitura por banda, sobre a caixa da união
    offsets = []
    for r in recortes:
        c0, r0 = round((r.bounds[0] - grid.origin_x) / grid.res), round((grid.origin_y - r.bounds[3]) / grid.res)
        expected = (np.arange(c0, c0 + 224)[None, :] * 3 + np.arange(r0, r0 + 224)[:, None] * 5) % 9000 + 1
        g = zarr.open_group(tmp_path / f"{r.id}.zarr", mode="r")
        assert g["done"][:].all() and g["valid"][0].all()
        for band in (0, 5, 11):
            assert (g["x"][0, band] == expected).all()
        offsets.append((round((r.bounds[0] - union[0]) / grid.res), round((union[3] - r.bounds[3]) / grid.res)))
    assert any(c for c, _ in offsets) and any(r for _, r in offsets)  # os dois eixos exercitam deslocamento não nulo
    assert sorted(offsets) == sorted(set(offsets)) and len(offsets) == 2  # recortes em posições distintas na caixa


def test_download_uncovered_pixels_are_invalid(tmp_path, monkeypatch):
    data_cfg = load_config("configs/data.yaml")
    grid = Grid.from_config(data_cfg)
    rec = grid.recorte(50, 45)
    by_date = {date(2024, 6, 25): {"029030": _fake_item("S2-16D_V2_029030_20240625", data_cfg)}}
    fills = {}

    def fake_read_mosaic(hrefs, bounds, g, fill, **_kw):
        name = hrefs[0].rsplit("/", 1)[1]
        fills[name] = fill
        dtype = {"SCL.tif": np.uint8, "CLEAROB.tif": np.uint8}.get(name, np.int16)
        return np.full((224, 224), fill, dtype)  # nada coberto: tudo preenchido com o fill pedido

    monkeypatch.setattr(dl, "read_mosaic", fake_read_mosaic)
    dl.download([rec], by_date, tmp_path, data_cfg, grid)
    g = zarr.open_group(tmp_path / f"{rec.id}.zarr", mode="r")
    assert not g["valid"][0].any() and (g["x"][0] == 0).all() and (g["doy"][0] == -1).all()
    assert fills["B04.tif"] == 0 and fills["CLEAROB.tif"] == 0 and fills["PROVENANCE.tif"] == -1
    assert fills["SCL.tif"] in data_cfg["bdc"]["invalid_scl"]


def test_cube_dir_defaults_are_separate():
    data_cfg = load_config("configs/data.yaml")
    assert dl.default_cube_dir("mini", data_cfg) != dl.default_cube_dir("extrema", data_cfg)
    assert dl.default_cube_dir("mini", data_cfg).name == "cube_mini"
    assert dl.default_cube_dir("extrema", data_cfg).name == "cube"


def _write_half_tiles(root, rec, grid, data_cfg, dtypes, values, nogeo=()):
    """Dois tiles sintéticos (oeste e leste, 112 px cada) que cobrem o recorte, um COG por camada.

    ``dtypes[camada] = (dtype_oeste, dtype_leste)`` e ``values[camada] = (valor_oeste, valor_leste)``;
    as camadas não citadas usam int16 e o valor 1. Devolve ``{tile: Item}`` com hrefs locais.
    Os pares ``(tile, camada)`` de ``nogeo`` saem sem CRS nem transformação, como o B03 de 2017-06-10.
    """
    half = grid.size_px // 2
    tiles = {}
    for tile, side in (("029030", 0), ("030030", 1)):
        item = pystac.Item(f"S2-16D_V2_{tile}_20240625", None, None, datetime=None,
                           properties={"start_datetime": "2024-06-25T00:00:00Z", "end_datetime": "2024-07-10T00:00:00Z"})
        for name in data_cfg["bdc"]["bands"] + ["SCL", "CLEAROB", "PROVENANCE"]:
            dtype = dtypes.get(name, ("int16", "int16"))[side]
            value = values.get(name, (1, 1))[side]
            path = root / f"{tile}_{name}.tif"
            x0 = rec.bounds[0] + side * half * grid.res
            geo = {} if (tile, name) in nogeo else {
                "crs": grid.crs, "transform": Affine(grid.res, 0, x0, 0, -grid.res, rec.bounds[3])}
            with rasterio.open(path, "w", driver="GTiff", height=grid.size_px, width=half, count=1, dtype=dtype,
                               **geo) as dst:
                dst.write(np.full((grid.size_px, half), value, dtype), 1)
            item.add_asset(name, pystac.Asset(href=str(path)))
        tiles[tile] = item
    return tiles


@pytest.mark.parametrize("layers", [
    # SCL uint8 num tile e int16 no outro (o caso real de 2017-05-09)
    {"dtypes": {"SCL": ("uint8", "int16")}, "values": {"SCL": (4, 5)}},
    # CLEAROB e PROVENANCE com dtypes diferentes
    {"dtypes": {"CLEAROB": ("uint8", "int16"), "PROVENANCE": ("int16", "int16")}, "values": {"CLEAROB": (1, 2)}},
    # bandas int16 num tile e uint16 no outro, com DN acima de 32767 (não pode dar a volta)
    {"dtypes": {f"B{b}": ("int16", "uint16") for b in ["01", "02", "03", "04", "05", "06", "07", "08", "8A", "09", "11", "12"]},
     "values": {f"B{b}": (100, 40000) for b in ["01", "02", "03", "04", "05", "06", "07", "08", "8A", "09", "11", "12"]}},
])
def test_download_mixed_cog_dtypes_end_to_end(tmp_path, layers):
    """O caminho completo (read_mosaic real, sem monkeypatch) com dtypes distintos entre tiles."""
    data_cfg = load_config("configs/data.yaml")
    grid = Grid.from_config(data_cfg)
    rec = grid.recorte(50, 45)
    src = tmp_path / "src"
    src.mkdir()
    values = {"SCL": (4, 4), "CLEAROB": (1, 1), "PROVENANCE": (180, 181), **layers["values"]}
    for name in ("B01", "B04", "B12"):
        values.setdefault(name, (100, 200))
    tiles = _write_half_tiles(src, rec, grid, data_cfg, layers["dtypes"], values)
    day = date(2024, 6, 25)
    assert dl.download([rec], {day: tiles}, tmp_path / "cube", data_cfg, grid) == 1

    g = zarr.open_group(tmp_path / "cube" / f"{rec.id}.zarr", mode="r")
    half = grid.size_px // 2
    assert g["x"].dtype == np.uint16 and g["done"][:].all() and g["doy"].dtype == np.int16
    for i, band in enumerate(data_cfg["bdc"]["bands"]):
        w, e = values.get(band, (1, 1))
        assert (g["x"][0, i, :, :half] == w).all() and (g["x"][0, i, :, half:] == e).all(), band
    w_doy, e_doy = values["PROVENANCE"]
    assert (g["doy"][0, :, :half] == w_doy).all() and (g["doy"][0, :, half:] == e_doy).all()
    assert g["valid"][0].all()  # SCL 4/5 e CLEAROB > 0 em ambos os lados


@NOGEO_OK
def test_main_inherits_georef_of_nogeo_band_and_warns(tmp_path, monkeypatch, capsys):
    """B03 do tile leste sem CRS: ``main`` herda a georreferência do irmão, avisa e gera o mesmo cubo."""
    data_cfg, aoi_cfg = load_config("configs/data.yaml"), load_config("configs/aoi.yaml")
    grid = Grid.from_config(data_cfg)
    (rec,), _, _ = dl.select_recortes("mini", data_cfg, aoi_cfg, grid)
    values = {"SCL": (4, 4), "CLEAROB": (1, 1), "PROVENANCE": (180, 181), "B03": (300, 400), "B01": (100, 200)}
    day = date(2024, 6, 25)
    args = ["--aoi", "mini", "--start", "2024-06-25", "--end", "2024-06-25"]
    cubes, outs, tile_sets = {}, {}, {}
    for label, nogeo in (("geo", ()), ("nogeo", (("030030", "B03"),))):
        src = tmp_path / f"src_{label}"
        src.mkdir()
        tile_sets[label] = _write_half_tiles(src, rec, grid, data_cfg, {}, values, nogeo=nogeo)
        monkeypatch.setattr(dl, "search_items", lambda cfg, bbox, start, end, t=tile_sets[label]: list(t.values()))
        assert dl.main([*args, "--cube-dir", str(tmp_path / label)]) == 0
        outs[label] = capsys.readouterr().out
        cubes[label] = zarr.open_group(tmp_path / label / f"{rec.id}.zarr", mode="r")

    bad_href = tile_sets["nogeo"]["030030"].assets["B03"].href
    assert f"WARN nogeo {day.isoformat()} {bad_href}\n" in outs["nogeo"]
    assert outs["nogeo"].count("WARN nogeo") == 1 and "WARN" not in outs["geo"]
    half = grid.size_px // 2
    assert (cubes["nogeo"]["x"][0, 2, :, half:] == 400).all()  # B03 leste: valor do COG sem CRS, no lugar certo
    for k in ("x", "valid", "doy", "date", "done"):
        assert np.array_equal(cubes["nogeo"][k][:], cubes["geo"][k][:]), k


def _dated_items(data_cfg, days):
    return [_fake_item(f"S2-16D_V2_029030_{d:%Y%m%d}", data_cfg) for d in days]


def _fake_reader(calls, fail_on=None):
    def fake_read_mosaic(hrefs, bounds, g, fill, **_kw):
        day = hrefs[0].split("/")[2][-8:]  # mem://<item_id>/<nome>.tif
        if fail_on is not None and day == fail_on:
            raise ValueError(f"mixed dtype across COGs: int16 and uint8 ({hrefs[0]})")
        calls.append(day)
        h, w = round((bounds[3] - bounds[1]) / g.res), round((bounds[2] - bounds[0]) / g.res)
        name = hrefs[0].rsplit("/", 1)[1]
        if name == "SCL.tif":
            return np.full((h, w), 4, np.uint8)
        if name == "CLEAROB.tif":
            return np.ones((h, w), np.uint8)
        if name == "PROVENANCE.tif":
            return np.full((h, w), 100, np.int16)
        return np.full((h, w), 1000 + int(day[-2:]), np.int16)
    return fake_read_mosaic


DAYS = [date(2024, 6, 25), date(2024, 7, 11), date(2024, 7, 27)]


def test_main_reopens_partial_cube_without_recreating(tmp_path, monkeypatch, capsys):
    """Cubo parcial (datas 0 e 2 feitas, 1 pendente): main reabre, imprime SKIP e só grava a pendente."""
    data_cfg = load_config("configs/data.yaml")
    grid = Grid.from_config(data_cfg)
    (rec,), _, _ = dl.select_recortes("mini", data_cfg, load_config("configs/aoi.yaml"), grid)
    g = create_cube(tmp_path / f"{rec.id}.zarr", DAYS, 224)
    rng = np.random.default_rng(0)
    for t in (0, 2):
        write_date(g, t, rng.integers(1, 9000, (12, 224, 224)).astype(np.uint16), rng.random((224, 224)) > 0.5,
                   rng.integers(1, 366, (224, 224)).astype(np.int16))
    before = {k: g[k][:].copy() for k in ("x", "valid", "doy", "date", "done")}
    assert before["done"].tolist() == [True, False, True]

    calls = []
    monkeypatch.setattr(dl, "search_items", lambda cfg, bbox, start, end: _dated_items(data_cfg, DAYS))
    monkeypatch.setattr(dl, "read_mosaic", _fake_reader(calls))
    assert dl.main(["--aoi", "mini", "--start", "2024-06-25", "--end", "2024-07-27", "--cube-dir", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "SKIP 2024-06-25" in out and "SKIP 2024-07-27" in out
    assert out.count("DATE ") == 1 and "DATE 2024-07-11 recortes=1" in out and "DONE n_dates=3" in out

    after = zarr.open_group(tmp_path / f"{rec.id}.zarr", mode="r")
    assert after["done"][:].all() and (after["date"][:] == before["date"]).all()  # mesmo eixo: não recriado
    for t in (0, 2):  # byte a byte iguais
        assert (after["x"][t] == before["x"][t]).all() and (after["valid"][t] == before["valid"][t]).all()
        assert (after["doy"][t] == before["doy"][t]).all()
    assert (after["x"][1] == 1011).all() and (after["doy"][1] == 100).all() and after["valid"][1].all()
    assert set(calls) == {"20240711"}  # só a data pendente foi lida


def test_main_resumes_after_failure_in_middle_date(tmp_path, monkeypatch, capsys):
    """O cenário do bug: a 2ª data falha (dtype misto); depois da correção, a rodada seguinte retoma dali."""
    data_cfg = load_config("configs/data.yaml")
    grid = Grid.from_config(data_cfg)
    (rec,), _, _ = dl.select_recortes("mini", data_cfg, load_config("configs/aoi.yaml"), grid)
    args = ["--aoi", "mini", "--start", "2024-06-25", "--end", "2024-07-27", "--cube-dir", str(tmp_path)]
    monkeypatch.setattr(dl, "search_items", lambda cfg, bbox, start, end: _dated_items(data_cfg, DAYS))

    monkeypatch.setattr(dl, "read_mosaic", _fake_reader([], fail_on="20240711"))
    with pytest.raises(ValueError, match="mixed dtype"):
        dl.main(args)
    capsys.readouterr()
    g = zarr.open_group(tmp_path / f"{rec.id}.zarr", mode="r")
    assert g["done"][:].tolist() == [True, False, False]
    first = g["x"][0].copy()

    calls = []
    monkeypatch.setattr(dl, "read_mosaic", _fake_reader(calls))
    assert dl.main(args) == 0
    out = capsys.readouterr().out
    assert "SKIP 2024-06-25" in out and out.count("DATE ") == 2
    after = zarr.open_group(tmp_path / f"{rec.id}.zarr", mode="r")
    assert after["done"][:].all() and (after["x"][0] == first).all()
    assert set(calls) == {"20240711", "20240727"}


def _download_days(tmp_path, monkeypatch, workers, reader):
    """Roda ``download`` no recorte do mini com ``bdc.read_workers = workers``; devolve o grupo Zarr."""
    data_cfg = load_config("configs/data.yaml")
    data_cfg["bdc"]["read_workers"] = workers
    grid = Grid.from_config(data_cfg)
    (rec,), _, _ = dl.select_recortes("mini", data_cfg, load_config("configs/aoi.yaml"), grid)
    by_date = {d: {"029030": it} for d, it in zip(DAYS, _dated_items(data_cfg, DAYS))}
    monkeypatch.setattr(dl, "read_mosaic", reader)
    assert dl.download([rec], by_date, tmp_path, data_cfg, grid) == len(DAYS)
    return zarr.open_group(tmp_path / f"{rec.id}.zarr", mode="r")


def test_download_reads_assets_in_parallel_within_gdal_env(tmp_path, monkeypatch):
    """Com read_workers > 1 as 15 leituras de uma data se sobrepõem, e cada uma vê o gdal_env do config."""
    import threading
    import time as _time

    base, lock = _fake_reader([]), threading.Lock()
    state = {"now": 0, "peak": 0, "timeouts": set()}

    def slow_reader(hrefs, bounds, g, fill, **kw):
        with lock:
            state["now"] += 1
            state["peak"] = max(state["peak"], state["now"])
        state["timeouts"].add(rasterio.env.getenv()["GDAL_HTTP_TIMEOUT"])  # levanta se não houver Env na thread
        _time.sleep(0.05)
        with lock:
            state["now"] -= 1
        return base(hrefs, bounds, g, fill, **kw)

    _download_days(tmp_path, monkeypatch, 8, slow_reader)
    assert state["peak"] > 1
    assert state["timeouts"] == {load_config("configs/data.yaml")["bdc"]["gdal_env"]["GDAL_HTTP_TIMEOUT"]}


def test_download_parallel_matches_sequential(tmp_path, monkeypatch):
    """1 thread e 8 threads gravam cubos idênticos (dados com valores distintos por banda e data)."""
    bands = load_config("configs/data.yaml")["bdc"]["bands"]

    def reader(hrefs, bounds, g, fill, **kw):
        out = _fake_reader([])(hrefs, bounds, g, fill, **kw)
        name = hrefs[0].rsplit("/", 1)[1][:-4]
        if name in bands:
            out = out + 10 * bands.index(name)  # cada banda com um valor próprio
        return out

    seq = _download_days(tmp_path / "seq", monkeypatch, 1, reader)
    par = _download_days(tmp_path / "par", monkeypatch, 8, reader)
    for k in ("x", "valid", "doy", "date", "done"):
        assert np.array_equal(seq[k][:], par[k][:]), k
    assert len({int(seq["x"][0, b, 0, 0]) for b in range(12)}) == 12  # as bandas ficaram nos canais certos


def _neg_reader(neg_by_band):
    """Leitor sintético: ``neg_by_band`` = {nome da banda: valor negativo no pixel (0, 0) da data 20240711}."""
    base = _fake_reader([])

    def fake_read_mosaic(hrefs, bounds, g, fill, **kw):
        out = base(hrefs, bounds, g, fill, **kw)
        name = hrefs[0].rsplit("/", 1)[1][:-4]
        if hrefs[0].split("/")[2].endswith("20240711") and name in neg_by_band:
            out[0, 0], out[0, 1] = neg_by_band[name], neg_by_band[name] // 2  # dois pixels afetados (o 2º com metade)
        return out
    return fake_read_mosaic


def test_main_clips_small_negative_dn_and_warns(tmp_path, monkeypatch, capsys):
    """Achado de 2017-09-30 (min=-5): -1000 <= DN < 0 vira 1, o pixel segue válido e sai uma linha WARN neg por banda."""
    data_cfg = load_config("configs/data.yaml")
    grid = Grid.from_config(data_cfg)
    (rec,), _, _ = dl.select_recortes("mini", data_cfg, load_config("configs/aoi.yaml"), grid)
    monkeypatch.setattr(dl, "search_items", lambda cfg, bbox, start, end: _dated_items(data_cfg, DAYS))
    monkeypatch.setattr(dl, "read_mosaic", _neg_reader({"B04": -6, "B12": -1000}))
    assert dl.main(["--aoi", "mini", "--start", "2024-06-25", "--end", "2024-07-27", "--cube-dir", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    lines = [ln for ln in out.splitlines() if ln.startswith("WARN neg")]
    assert lines == ["WARN neg 2024-07-11 B04 n=2 min=-6", "WARN neg 2024-07-11 B12 n=2 min=-1000"]
    g = zarr.open_group(tmp_path / f"{rec.id}.zarr", mode="r")
    assert g["x"].dtype == np.uint16
    assert g["x"][1, 3, 0, 0] == 1 and g["x"][1, 3, 0, 1] == 1  # B04 é o 4º canal
    assert g["x"][1, 11, 0, 0] == 1 and g["x"][1, 11, 0, 1] == 1
    assert g["valid"][1, 0, 0] and g["valid"][1, 0, 1] and g["valid"][1].all()
    assert (g["x"][1, 3, 1:, 1:] == 1011).all()  # o resto do recorte não muda


def test_main_fails_on_dn_below_clip_limit(tmp_path, monkeypatch, capsys):
    data_cfg = load_config("configs/data.yaml")
    monkeypatch.setattr(dl, "search_items", lambda cfg, bbox, start, end: _dated_items(data_cfg, DAYS))
    monkeypatch.setattr(dl, "read_mosaic", _neg_reader({"B04": -1001}))
    with pytest.raises(ValueError, match="negative DN"):
        dl.main(["--aoi", "mini", "--start", "2024-06-25", "--end", "2024-07-27", "--cube-dir", str(tmp_path)])


# --- rede ---------------------------------------------------------------------


@pytest.fixture(scope="module")
def mini_cube(tmp_path_factory):
    d = tmp_path_factory.mktemp("cube")
    assert dl.main(ARGS + ["--cube-dir", str(d)]) == 0
    return zarr.open_group(d / "r050c045.zarr", mode="r")


@pytest.mark.network
def test_download_mini_one_date(mini_cube):
    assert mini_cube["x"].shape == (1, 12, 224, 224) and mini_cube["x"].dtype == np.uint16
    assert mini_cube["date"][:].tolist() == [np.datetime64("2024-06-25", "D").astype(int)]
    assert mini_cube["done"][:].all() and mini_cube["valid"][0].any()


@pytest.mark.network
def test_download_is_resumable(tmp_path, capsys):
    dl.main(ARGS + ["--cube-dir", str(tmp_path)])
    before = zarr.open_group(tmp_path / "r050c045.zarr")["x"][:]
    capsys.readouterr()
    assert dl.main(ARGS + ["--cube-dir", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "SKIP 2024-06-25" in out and "DATE " not in out
    assert (zarr.open_group(tmp_path / "r050c045.zarr")["x"][:] == before).all()


@pytest.mark.network
@pytest.mark.weights
def test_c1_cube_recorte_to_tokens(mini_cube, real_encoder):  # marco C1 (§7)
    y = real_encoder(torch.from_numpy(mini_cube["x"][0][None]))
    grid = y.reshape(1, 14, 14, 768)
    assert torch.isfinite(grid).all() and grid.std() > 0
