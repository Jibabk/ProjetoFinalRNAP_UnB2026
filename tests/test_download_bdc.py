"""Download retomável do BDC para cubos Zarr e marco C1 (PLANO §3.2 e §7)."""
import importlib.util
from datetime import date

import numpy as np
import pystac
import pytest
import torch
import zarr

from terrafm_temporal.data.bdc import create_cube, write_date
from terrafm_temporal.data.tiling import Grid
from terrafm_temporal.utils import load_config, repo_path

_spec = importlib.util.spec_from_file_location("dl", repo_path("scripts/01_download_bdc.py"))
dl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dl)

ARGS = ["--aoi", "mini", "--start", "2024-06-25", "--end", "2024-07-10"]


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

    def fake_read_mosaic(hrefs, bounds, g, fill):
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

    def fake_read_mosaic(hrefs, bounds, g, fill):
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

    def fake_read_mosaic(hrefs, bounds, g, fill):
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
