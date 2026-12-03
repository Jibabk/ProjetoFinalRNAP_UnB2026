"""Testes dos atributos anuais (mediana por ano de pixels válidos) com dados sintéticos (offline)."""
import importlib.util
import warnings

import numpy as np
import pytest
import yaml
import zarr

from terrafm_temporal.data.annual import N_FEAT, annual_features, create_annual_store, write_annual_year
from terrafm_temporal.utils import repo_path

S = 4
_spec = importlib.util.spec_from_file_location("annual_script", repo_path("scripts/05b_annual_features.py"))
script = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(script)


def _day(y, m=6, d=1):
    return int((np.datetime64(f"{y:04d}-{m:02d}-{d:02d}") - np.datetime64("1970-01-01")).astype(int))


def _x(dn_by_band: dict, T: int) -> np.ndarray:
    x = np.zeros((T, 12, S, S), np.uint16)
    for b, v in dn_by_band.items():
        x[:, b] = np.asarray(v, np.uint16).reshape(-1, 1, 1)
    return x


def test_annual_median_over_valid_only():
    x = _x({0: [1000, 3000, 9000]}, 3)
    valid = np.ones((3, S, S), bool)
    valid[2] = False
    days = np.array([_day(2020, 1), _day(2020, 5), _day(2020, 9)], np.int32)
    f = annual_features(x, valid, days, [2020])
    assert f.shape == (1, N_FEAT, S, S) and f.dtype == np.float16
    assert np.allclose(f[0, 0], 0.2, atol=1e-3)


def test_annual_ndvi_nbr():
    x = _x({7: [4000], 3: [1000], 11: [2000]}, 1)
    f = annual_features(x, np.ones((1, S, S), bool), np.array([_day(2020)], np.int32), [2020])
    assert np.allclose(f[0, 12], 0.6, atol=1e-3)  # NDVI = (B08 - B04) / (B08 + B04)
    assert np.allclose(f[0, 13], 1 / 3, atol=1e-3)  # NBR = (B08 - B12) / (B08 + B12)


def test_annual_index_is_median_of_per_date_values():
    days = np.array([_day(2020, 1), _day(2020, 5), _day(2020, 9)], np.int32)
    x = _x({7: [9000, 1000, 2000], 3: [1000, 0, 1000]}, 3)  # NDVI por data: 0.8, 1.0, 0.333 -> mediana 0.8
    f = annual_features(x, np.ones((3, S, S), bool), days, [2020])
    ndvi_of_median_bands = (0.2 - 0.1) / (0.2 + 0.1)  # 0.333, difere da mediana dos índices
    assert np.allclose(f[0, 12], 0.8, atol=1e-3) and not np.allclose(f[0, 12], ndvi_of_median_bands, atol=1e-2)


def test_annual_no_valid_pixel_is_zero():
    x = _x({0: [1000, 1000]}, 2)
    valid = np.ones((2, S, S), bool)
    valid[:, 0, 0] = False
    days = np.array([_day(2020, 1), _day(2020, 5)], np.int32)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        f = annual_features(x, valid, days, [2020, 2021])
    assert (f[0, :, 0, 0] == 0).all() and f[0, 0, 1, 1] > 0
    assert (f[1] == 0).all()  # ano sem nenhuma data


def test_annual_year_from_days_not_position():
    x = _x({0: [1000, 5000, 1000, 5000]}, 4)
    days = np.array([_day(2019, 1), _day(2020, 1), _day(2019, 6), _day(2020, 6)], np.int32)
    f = annual_features(x, np.ones((4, S, S), bool), days, [2019, 2020])
    assert np.allclose(f[0, 0], 0.1, atol=1e-3) and np.allclose(f[1, 0], 0.5, atol=1e-3)


def test_annual_store_done_last(tmp_path):
    store = create_annual_store(tmp_path / "a.zarr", [2019, 2020], S)
    assert store["feat"].shape == (2, N_FEAT, S, S) and store["year"][:].tolist() == [2019, 2020]
    with pytest.raises(ValueError):
        write_annual_year(store, 0, np.zeros((N_FEAT, S + 1, S + 1), np.float16))
    assert not store["done"][:].any()

    class _FailingFeat:  # simula falha no meio da gravação de feat
        shape = store["feat"].shape

        def __setitem__(self, key, value):
            raise OSError("disk full")

    class _FakeStore:
        def __getitem__(self, name):
            return _FailingFeat() if name == "feat" else store[name]

    with pytest.raises(OSError):
        write_annual_year(_FakeStore(), 0, np.ones((N_FEAT, S, S), np.float16))
    assert not store["done"][:].any()  # done[y] continua False
    write_annual_year(store, 1, np.ones((N_FEAT, S, S), np.float16))
    assert store["done"][:].tolist() == [False, True]
    again = create_annual_store(tmp_path / "a.zarr", [2019, 2020], S)  # reabre sem apagar
    assert again["done"][:].tolist() == [False, True]
    with pytest.raises(ValueError):
        create_annual_store(tmp_path / "a.zarr", [2019, 2021], S)
    with pytest.raises(ValueError):
        create_annual_store(tmp_path / "a.zarr", [2019, 2020], S * 2)


def test_main_prints_done_line(tmp_path, monkeypatch, capsys):
    cube_dir = tmp_path / "cube_mini"
    cube_dir.mkdir()
    days = np.array([_day(2019, 1), _day(2020, 1), _day(2020, 6)], np.int32)
    g = zarr.open_group(str(cube_dir / "r0.zarr"), mode="w")
    g.create_array("x", shape=(3, 12, S, S), chunks=(1, 12, S, S), dtype=np.uint16, fill_value=0)
    g.create_array("valid", shape=(3, S, S), chunks=(1, S, S), dtype=np.bool_, fill_value=False)
    g.create_array("date", shape=(3,), chunks=(3,), dtype=np.int32, fill_value=0)
    g["x"][:] = 2000
    g["valid"][:] = True
    g["date"][:] = days
    cfg = tmp_path / "data.yaml"
    cfg.write_text(yaml.safe_dump({"paths": {"cube_mini": str(cube_dir), "annual_mini": str(tmp_path / "annual_mini")}}))
    assert script.main(["--config", str(cfg), "--aoi", "mini"]) == 0
    out = capsys.readouterr().out
    assert "RECORTE r0 written=2" in out and "DONE n_recortes=1 n_years=2" in out
    st = zarr.open_group(str(tmp_path / "annual_mini" / "r0.zarr"), mode="r")
    assert st["done"][:].all() and np.allclose(st["feat"][0, 0], 0.2, atol=1e-3)
    assert script.main(["--config", str(cfg), "--aoi", "mini"]) == 0  # retoma: nada a gravar
    assert "SKIP r0" in capsys.readouterr().out
