"""Testes da extração retomável de tokens (PLANO §4.1): encoder falso e cubos sintéticos."""
import datetime as dt
import importlib.util

import numpy as np
import pytest
import torch
import yaml
import zarr

from terrafm_temporal.data import bdc, tokens
from terrafm_temporal.utils import REPO_ROOT, repo_path

S, P, D = 32, 16, 6
N = (S // P) ** 2
DATES = [dt.date(2024, 1, 1), dt.date(2024, 1, 17), dt.date(2024, 2, 2)]


class FakeEncoder(torch.nn.Module):
    """Devolve ``[B,N,D]`` determinístico: média por patch da banda 0 repetida em D, mais o índice da coluna."""

    def __init__(self, fail_on_call: int | None = None):
        super().__init__()
        self.calls = 0
        self.fail_on_call = fail_on_call

    def forward(self, x):
        self.calls += 1
        if self.fail_on_call == self.calls:
            raise RuntimeError("boom")
        b = x.shape[0]
        m = x[:, 0].reshape(b, S // P, P, S // P, P).mean(dim=(2, 4)).reshape(b, N, 1)
        return m.expand(b, N, D).contiguous()


def make_cube(path, dates=DATES, done=True, seed=0):
    rng = np.random.default_rng(seed)
    cube = bdc.create_cube(path, dates, S)
    if done:
        for t in range(len(dates)):
            x = rng.integers(1, 5000, size=(12, S, S), dtype=np.uint16)
            valid = np.ones((S, S), dtype=bool)
            valid[:P, :P] = False  # patch 0 inválido
            doy = np.full((S, S), 10 * (t + 1), dtype=np.int16)
            bdc.write_date(cube, t, x, valid, doy)
    return cube


def make_store(path, cube):
    return tokens.create_token_store(path, cube["date"][:], N, D)


def test_extract_writes_requested_dates_only(tmp_path):
    cube = make_cube(tmp_path / "c.zarr")
    store = make_store(tmp_path / "t.zarr", cube)
    n = tokens.extract_recorte(cube, store, FakeEncoder(), [1], 2, "cpu", P, 0.5)
    assert n == 1
    assert store["done"][:].tolist() == [False, True, False]
    expected = cube["x"][1, 0].astype(np.float32).reshape(2, P, 2, P).mean(axis=(1, 3)).reshape(N)
    got = store["tokens"][1]
    assert got.dtype == np.float16
    np.testing.assert_allclose(got[:, 0].astype(np.float32), expected, rtol=1e-3)
    assert store["token_valid"][1].tolist() == [False, True, True, True]
    assert store["token_doy"][1].tolist() == [-1, 20, 20, 20]
    assert not store["tokens"][0].any()


def test_extract_skips_done_dates(tmp_path):
    cube = make_cube(tmp_path / "c.zarr")
    store = make_store(tmp_path / "t.zarr", cube)
    enc = FakeEncoder()
    assert tokens.extract_recorte(cube, store, enc, [0, 1, 2], 2, "cpu", P, 0.5) == 3
    calls = enc.calls
    assert tokens.extract_recorte(cube, store, enc, [0, 1, 2], 2, "cpu", P, 0.5) == 0
    assert enc.calls == calls


def test_extract_marks_done_only_after_write(tmp_path):
    cube = make_cube(tmp_path / "c.zarr")
    store = make_store(tmp_path / "t.zarr", cube)
    with pytest.raises(RuntimeError, match="boom"):
        tokens.extract_recorte(cube, store, FakeEncoder(fail_on_call=2), [0, 1, 2], 2, "cpu", P, 0.5)
    assert store["done"][:].tolist() == [True, True, False]


def test_extract_rejects_cube_date_not_done(tmp_path):
    cube = make_cube(tmp_path / "c.zarr", done=False)
    store = make_store(tmp_path / "t.zarr", cube)
    with pytest.raises(RuntimeError, match="not done"):
        tokens.extract_recorte(cube, store, FakeEncoder(), [0], 2, "cpu", P, 0.5)
    assert not store["done"][:].any()


def _load_script():
    spec = importlib.util.spec_from_file_location("extract_tokens_script", REPO_ROOT / "scripts" / "04_extract_tokens.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def script_env(tmp_path, monkeypatch):
    """Config temporária com 2 recortes sintéticos; o encoder real é trocado pelo falso."""
    cube_dir, tok_dir = tmp_path / "cube_mini", tmp_path / "tokens_mini"
    for rid, seed in (("r000c000", 0), ("r000c001", 1)):
        make_cube(cube_dir / f"{rid}.zarr", seed=seed)
    cfg = {"paths": {"cube_mini": str(cube_dir), "cube": str(tmp_path / "cube"),
                     "tokens_mini": str(tok_dir), "tokens": str(tmp_path / "tokens")},
           "tokens": {"patch_px": P, "min_valid_frac": 0.5, "batch_size": 2, "device": "cpu"}}
    cfg_path = tmp_path / "data.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    mod = _load_script()
    monkeypatch.setattr(mod, "load_encoder", lambda model_cfg, device: FakeEncoder())
    monkeypatch.setattr(mod, "EMBED_DIM", D)
    return mod, cfg_path, tok_dir


def test_main_unknown_date_fails_before_writing(script_env):
    mod, cfg_path, tok_dir = script_env
    with pytest.raises(ValueError, match="2024-03-01"):
        mod.main(["--config", str(cfg_path), "--aoi", "mini", "--dates", "2024-01-17", "2024-03-01"])
    assert not tok_dir.exists()


def test_main_prints_done_line(script_env, capsys):
    mod, cfg_path, tok_dir = script_env
    assert mod.main(["--config", str(cfg_path), "--aoi", "mini"]) == 0
    out = capsys.readouterr().out
    assert "DONE n_recortes=2 n_dates=3" in out
    assert out.count("RECORTE ") == 2
    for rid in ("r000c000", "r000c001"):
        assert zarr.open_group(str(tok_dir / f"{rid}.zarr"), mode="r")["done"][:].all()
    # segunda rodada: tudo pulado
    mod.main(["--config", str(cfg_path), "--aoi", "mini"])
    out = capsys.readouterr().out
    assert out.count("SKIP ") == 2 and "RECORTE " not in out


def test_main_dates_subset_then_resume(script_env, capsys):
    mod, cfg_path, tok_dir = script_env
    mod.main(["--config", str(cfg_path), "--aoi", "mini", "--dates", "2024-01-17"])
    out = capsys.readouterr().out
    assert "DONE n_recortes=2 n_dates=1" in out
    st = zarr.open_group(str(tok_dir / "r000c000.zarr"), mode="r")
    assert st["done"][:].tolist() == [False, True, False]
    mod.main(["--config", str(cfg_path), "--aoi", "mini"])
    st = zarr.open_group(str(tok_dir / "r000c000.zarr"), mode="r")
    assert st["done"][:].all()


@pytest.mark.weights
def test_token_index_matches_patch_grid(real_encoder, terrafm_cfg):
    path = repo_path("data/cube_mini/r050c045.zarr")
    if not path.exists():
        pytest.skip("mini cube missing")
    cube = zarr.open_group(str(path), mode="r")
    x = cube["x"][int(np.argmax(cube["valid"][:].mean(axis=(1, 2))))].copy()
    x2 = x.copy()
    x2[:, 2 * 16:3 * 16, 9 * 16:10 * 16] = 3000
    batch = torch.from_numpy(np.stack([x, x2]).astype(np.float32))
    with torch.no_grad():
        out = real_encoder(batch)
    diff = (out[1] - out[0]).norm(dim=-1)
    assert int(diff.argmax()) == 2 * 14 + 9
