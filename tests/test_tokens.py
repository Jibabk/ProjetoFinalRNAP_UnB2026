"""Testes de data/tokens.py: validade e dia do ano por patch, e o armazém Zarr de tokens (PLANO §4.1)."""
import numpy as np
import pytest

from terrafm_temporal.data.tokens import (
    create_token_store,
    token_doy,
    token_validity,
    write_token_date,
)

S, P = 32, 16  # 2x2 patches


def test_token_validity_threshold():
    valid = np.zeros((2, S, S), dtype=bool)
    valid[0, :P, :P] = True  # patch 0 de t=0: 100%
    # patch 0 de t=1: exatamente 50% (128 de 256 pixels)
    valid[1, :8, :P] = True
    # patch 1 de t=1: 127/256 = 49,6% (nada em volta)
    flat = np.zeros(P * P, dtype=bool)
    flat[:127] = True
    valid[1, :P, P:] = flat.reshape(P, P)
    out = token_validity(valid, P, 0.5)
    assert out.shape == (2, 4) and out.dtype == bool
    assert out[0, 0] and out[1, 0]
    assert not out[1, 1]


def test_token_validity_index_order():
    valid = np.ones((1, S, S), dtype=bool)
    valid[0, :P, P:] = False  # patch na linha 0, coluna 1
    out = token_validity(valid, P, 0.5)
    assert out.tolist() == [[True, False, True, True]]


def test_token_validity_all_nodata_patch():
    valid = np.zeros((3, S, S), dtype=bool)
    out = token_validity(valid, P, 0.5)
    assert out.shape == (3, 4)
    assert not out.any()


def test_token_validity_rejects_indivisible_size():
    with pytest.raises(ValueError):
        token_validity(np.ones((1, 30, 30), dtype=bool), P, 0.5)
    with pytest.raises(ValueError):
        token_doy(np.ones((1, 30, 30), dtype=np.int16), np.ones((1, 30, 30), dtype=bool), P)


def test_token_doy_median_of_valid_pixels():
    doy = np.full((1, S, S), 300, dtype=np.int16)
    valid = np.zeros((1, S, S), dtype=bool)
    doy[0, :P, :P] = 300
    doy[0, :4, :4] = 100  # 16 pixels com doy 100
    valid[0, :4, :4] = True  # só estes são válidos; o resto do patch tem 300 inválido
    out = token_doy(doy, valid, P)
    assert out.dtype == np.int16 and out.shape == (1, 4)
    assert out[0, 0] == 100


def test_token_doy_rounds_and_flags_empty():
    doy = np.full((1, S, S), -1, dtype=np.int16)
    valid = np.zeros((1, S, S), dtype=bool)
    # patch 0: dois pixels válidos, 100 e 101 -> mediana 100,5 -> np.rint = 100 (par)
    doy[0, 0, 0], doy[0, 0, 1] = 100, 101
    valid[0, 0, :2] = True
    # patch 1: pixel válido com doy -1 não conta -> sem dado
    valid[0, 0, P] = True
    out = token_doy(doy, valid, P)
    assert out[0, 0] == 100
    assert out[0, 1] == -1  # válido, mas doy = -1
    assert out[0, 2] == -1 and out[0, 3] == -1  # nenhum pixel válido


def test_token_store_create_reopen_and_mismatch(tmp_path):
    days = np.array([100, 116, 132], dtype=np.int32)
    path = tmp_path / "r.zarr"
    g = create_token_store(path, days, n_tokens=4, dim=8)
    assert g["tokens"].shape == (3, 4, 8) and g["tokens"].dtype == np.float16
    assert g["tokens"].chunks == (1, 4, 8)
    assert g["token_valid"].dtype == np.bool_ and g["token_valid"].shape == (3, 4)
    assert g["token_doy"].dtype == np.int16 and (g["token_doy"][:] == -1).all()
    assert np.array_equal(g["date"][:], days)
    assert not g["done"][:].any()

    write_token_date(g, 1, np.ones((4, 8), np.float16), np.ones(4, bool), np.full(4, 120, np.int16))
    g2 = create_token_store(path, days, n_tokens=4, dim=8)  # reabre sem apagar
    assert g2["done"][:].tolist() == [False, True, False]

    with pytest.raises(ValueError):
        create_token_store(path, days + 1, n_tokens=4, dim=8)
    with pytest.raises(ValueError):
        create_token_store(path, days, n_tokens=9, dim=8)


def test_token_store_recreates_interrupted_creation(tmp_path):
    days = np.array([100, 116], dtype=np.int32)
    path = tmp_path / "r.zarr"
    g = create_token_store(path, days, n_tokens=4, dim=8)
    g["date"][:] = 0  # simula criação interrompida antes de gravar o eixo do tempo
    g2 = create_token_store(path, days, n_tokens=4, dim=8)
    assert np.array_equal(g2["date"][:], days)


def test_write_token_date_sets_done_last(tmp_path):
    days = np.array([100, 116], dtype=np.int32)
    g = create_token_store(tmp_path / "r.zarr", days, n_tokens=4, dim=8)

    class Boom:
        def __setitem__(self, key, value):
            raise OSError("disk full")

    class Fake:  # delega ao grupo real, exceto o 2º array gravado
        def __getitem__(self, name):
            return Boom() if name == "token_valid" else g[name]

    with pytest.raises(OSError):
        write_token_date(Fake(), 0, np.ones((4, 8), np.float16), np.ones(4, bool), np.zeros(4, np.int16))
    assert not g["done"][0]
    write_token_date(g, 0, np.ones((4, 8), np.float16), np.ones(4, bool), np.zeros(4, np.int16))
    assert g["done"][0]


def test_token_doy_index_order():
    doy = np.zeros((1, S, S), dtype=np.int16)
    doy[0, :P, :P], doy[0, :P, P:], doy[0, P:, :P], doy[0, P:, P:] = 10, 20, 30, 40
    out = token_doy(doy, np.ones((1, S, S), dtype=bool), P)
    assert out.tolist() == [[10, 20, 30, 40]]
