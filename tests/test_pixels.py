"""Testes das séries anuais por pixel e das amostras de B2, com dados sintéticos (offline)."""
import importlib.util

import numpy as np
import pytest
import yaml
import zarr

from terrafm_temporal.data.mapbiomas import write_labels
from terrafm_temporal.data.pixels import N_CH, N_STEPS, build_samples, sample_pixels, year_series
from terrafm_temporal.data.tokens import create_token_store, write_token_date
from terrafm_temporal.utils import repo_path

_spec = importlib.util.spec_from_file_location("pixel_script", repo_path("scripts/05c_pixel_samples.py"))
script = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(script)

S = 8


def _day(y, m=1, d=1):
    return int((np.datetime64(f"{y:04d}-{m:02d}-{d:02d}") - np.datetime64("1970-01-01")).astype(int))


def _days(year, n=N_STEPS):
    """``n`` datas crescentes dentro do ``year`` (passo de 15 dias)."""
    return np.array([_day(year) + 15 * k for k in range(n)], np.int32)


def test_year_series_shape_and_scale():
    days = np.concatenate([_days(2019), _days(2020)])
    x = np.full((46, 12, S, S), 1000, np.uint16)
    out = year_series(x, np.ones((46, S, S), bool), days, [2019, 2020])
    assert out.shape == (2, N_STEPS, N_CH, S, S) and out.dtype == np.float16
    assert np.allclose(out[:, :, :12], 0.1, atol=1e-3)
    assert (out[:, :, 13] == 1).all()


def test_year_series_ndvi_channel():
    x = np.zeros((N_STEPS, 12, S, S), np.uint16)
    x[:, 7], x[:, 3] = 4000, 1000
    out = year_series(x, np.ones((N_STEPS, S, S), bool), _days(2020), [2020])
    assert np.allclose(out[0, :, 12], 0.6, atol=1e-3)


def test_year_series_zeroes_invalid_steps():
    rng = np.random.default_rng(0)
    x = rng.integers(500, 5000, (N_STEPS, 12, S, S)).astype(np.uint16)
    valid = np.ones((N_STEPS, S, S), bool)
    valid[3, 1, 2] = False
    out = year_series(x, valid, _days(2020), [2020])
    assert (out[0, 3, :, 1, 2] == 0).all()  # 13 canais e a flag
    assert out[0, 3, 13, 0, 0] == 1 and out[0, 3, :13, 0, 0].any()
    x[3, :, 1, 2] = 9999  # o conteúdo inválido não pode chegar à saída
    assert (year_series(x, valid, _days(2020), [2020])[0, 3, :, 1, 2] == 0).all()


def test_year_series_groups_by_date_year():
    # datas de 2019 e 2020 intercaladas (e fora de ordem): cada janela só com o seu ano, em ordem de data
    d19, d20 = _days(2019), _days(2020)
    days = np.empty(46, np.int32)
    days[0::2], days[1::2] = d20[::-1], d19  # 2020 em ordem decrescente
    x = np.zeros((46, 12, S, S), np.uint16)
    x[0::2, 0] = ((d20[::-1] - _day(2020)) // 15 + 100)[:, None, None]  # DN codifica o passo (100..122) de 2020
    x[1::2, 0] = ((d19 - _day(2019)) // 15 + 200)[:, None, None]  # e de 2019 (200..222)
    out = year_series(x, np.ones((46, S, S), bool), days, [2019, 2020])
    assert np.allclose(out[0, :, 0, 0, 0] * 1e4, np.arange(200, 223), atol=0.5)
    assert np.allclose(out[1, :, 0, 0, 0] * 1e4, np.arange(100, 123), atol=0.5)


def test_year_series_rejects_wrong_count():
    x = np.zeros((22, 12, S, S), np.uint16)
    with pytest.raises(ValueError):
        year_series(x, np.ones((22, S, S), bool), _days(2020, 22), [2020])


def test_sample_pixels_skips_unlabeled():
    forest = np.full((2, S, S), -1, np.int8)
    forest[1, 2, 3] = 0
    forest[0, 5, 5] = 1
    rows, cols = sample_pixels(forest, 100, np.random.default_rng(0))
    assert sorted(zip(rows.tolist(), cols.tolist())) == [(2, 3), (5, 5)]  # n maior que o disponível -> todos
    forest[:] = 1
    forest[:, 0] = -1  # linha 0 sem rótulo
    rows, cols = sample_pixels(forest, 20, np.random.default_rng(0))
    assert len(rows) == 20 and (rows > 0).all()
    assert len(set(zip(rows.tolist(), cols.tolist()))) == 20  # sem reposição


def _make_world(tmp_path, splits, years=(2019, 2020)):
    """CSV, tokens (mínimos), rótulos e cubo sintéticos; devolve o data_cfg."""
    paths = {k: tmp_path / k for k in ("tokens", "labels", "cube")}
    for p in paths.values():
        p.mkdir()
    lines = ["recorte_id,row,col,x_min,y_max,split,block"]
    days = np.concatenate([_days(y) for y in years])
    for i, (rid, sp) in enumerate(splits.items()):
        lines.append(f"{rid},{i},0,0.0,0.0,{sp},{i}")
        store = create_token_store(paths["tokens"] / f"{rid}.zarr", days, 2, 2)
        for t in range(len(days)):
            write_token_date(store, t, np.zeros((2, 2), np.float16), np.ones(2, bool), np.zeros(2, np.int16))
        cls = np.full((len(years), S, S), 3, np.uint8)
        cls[1, :, :4] = 0  # sem dado nas colunas 0..3 do segundo ano
        write_labels(paths["labels"] / f"{rid}.zarr", list(years), cls)
        cube = zarr.open_group(str(paths["cube"] / f"{rid}.zarr"), mode="w")
        cube.create_array("x", shape=(len(days), 12, S, S), chunks=(1, 12, S, S), dtype=np.uint16, fill_value=0)
        cube["x"][:] = np.full((len(days), 12, S, S), 1000 + 10 * i, np.uint16)
        cube.create_array("valid", shape=(len(days), S, S), chunks=(1, S, S), dtype=np.bool_, fill_value=False)
        cube["valid"][:] = True
        cube.create_array("date", shape=(len(days),), chunks=(len(days),), dtype=np.int32, fill_value=0)
        cube["date"][:] = days
    (tmp_path / "recortes.csv").write_text("\n".join(lines) + "\n")
    return {"paths": {"splits": str(tmp_path / "recortes.csv"), "tokens": str(paths["tokens"]),
                      "labels": str(paths["labels"]), "cube": str(paths["cube"]),
                      "pixel_samples": str(tmp_path / "pix")}}


def test_build_samples_shapes_and_labels(tmp_path):
    cfg = _make_world(tmp_path, {"r1": "train", "r0": "train", "r2": "val"})
    seen = []
    out = build_samples(cfg, "train", "extrema", 10, 2026, on_recorte=lambda rid, n, s: seen.append((rid, n)))
    assert seen == [("r0", 10), ("r1", 10)]
    assert out["x"].shape == (20, 2, N_STEPS, N_CH) and out["x"].dtype == np.float16
    assert out["y"].shape == (20, 2) and out["y"].dtype == np.int8
    assert out["years"].tolist() == [2019, 2020]
    assert set(out["recorte_id"].tolist()) == {"r0", "r1"}
    assert ((out["y"][:, 0] == 1)).all()
    for p in range(20):  # rótulo bate com a posição sorteada
        assert out["y"][p, 1] == (1 if out["col"][p] >= 4 else -1)


def test_samples_never_open_test(tmp_path, monkeypatch):
    cfg = _make_world(tmp_path, {"a": "train", "b": "val", "c": "test"})
    opened = []
    real = zarr.open_group
    monkeypatch.setattr(zarr, "open_group", lambda p, *a, **k: (opened.append(str(p)), real(p, *a, **k))[1])
    for split in ("train", "val"):
        build_samples(cfg, split, "extrema", 5, 2026)
    assert opened and not any("c.zarr" in p for p in opened)
    with pytest.raises(ValueError):
        build_samples(cfg, "test", "extrema", 5, 2026)


def test_main_prints_done_lines(tmp_path, monkeypatch, capsys):
    cfg = _make_world(tmp_path, {"a": "train", "b": "val"})
    cfg_path = tmp_path / "data.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    assert script.main(["--config", str(cfg_path), "--aoi", "extrema"]) == 0
    out = capsys.readouterr().out
    assert "RECORTE a split=train n=" in out and "RECORTE b split=val n=" in out
    assert "DONE split=train n_pixels=" in out and "DONE split=val n_pixels=" in out
    z = np.load(tmp_path / "pix" / "train.npz")
    assert z["x"].shape[1:] == (2, N_STEPS, N_CH) and set(z.files) == {"x", "y", "recorte_id", "row", "col", "years"}
