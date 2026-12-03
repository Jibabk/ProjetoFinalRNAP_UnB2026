"""Atributos anuais a 10 m para o decodificador (PLANO §4.5).

Por ano, a mediana das datas válidas de cada pixel: 12 bandas em refletância (DN × 1e-4) mais NDVI e NBR
calculados por data e depois medianados da mesma forma. Pixel sem nenhuma data válida no ano fica com os 14 atributos em 0.
Layout do Zarr: ``feat[Y,14,S,S]`` float16 (chunk de um ano), ``year[Y]`` int16 e ``done[Y]`` bool.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import zarr

N_BANDS = 12
N_FEAT = N_BANDS + 2
SCALE = 1e-4  # DN -> refletância (bdc.scale em configs/data.yaml)
_B04, _B08, _B12 = 3, 7, 11  # posições em S2_BANDS
_ARRAYS = ("feat", "year", "done")


def _normalized_diff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``(a - b) / (a + b)``, 0 onde a soma é 0."""
    den = a + b
    return np.where(den != 0, (a - b) / np.where(den != 0, den, 1), 0.0)


def years_of_days(days: np.ndarray) -> np.ndarray:
    """Ano civil de cada dia desde 1970-01-01."""
    return np.asarray(days, dtype="datetime64[D]").astype("datetime64[Y]").astype(int) + 1970


def annual_features(x: np.ndarray, valid: np.ndarray, days: np.ndarray, years: list[int]) -> np.ndarray:
    """``x uint16[T,12,S,S]``, ``valid bool[T,S,S]``, ``days int32[T]`` -> ``float16[Y,14,S,S]``.

    O ano de cada data vem de ``days``, não da posição. Ano sem datas válidas num pixel dá 0.
    """
    days = np.asarray(days)
    if x.ndim != 4 or x.shape[1] != N_BANDS or valid.shape != (x.shape[0],) + x.shape[2:] or len(days) != x.shape[0]:
        raise ValueError(f"inconsistent shapes: x {x.shape}, valid {valid.shape}, days {days.shape}")
    day_year = years_of_days(days)
    out = np.zeros((len(years), N_FEAT) + x.shape[2:], dtype=np.float16)
    for k, y in enumerate(years):
        sel = np.flatnonzero(day_year == y)
        if sel.size == 0:
            continue
        ok = valid[sel][:, None]
        refl = x[sel].astype(np.float32) * SCALE  # [T',12,S,S]
        # Índices por data (NaN onde inválido); a mediana vem depois (decisão R6)
        idx = np.stack([_normalized_diff(refl[:, _B08], refl[:, _B04]),
                        _normalized_diff(refl[:, _B08], refl[:, _B12])], axis=1)  # [T',2,S,S]
        v = np.where(ok, np.concatenate([refl, idx], axis=1), np.nan)  # [T',14,S,S]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # "All-NaN slice" é o caso esperado de pixel sem dado
            feat = np.nanmedian(v, axis=0)  # [14,S,S]
        out[k] = np.nan_to_num(feat, nan=0.0).astype(np.float16)
    return out


def _open_complete(path: Path) -> zarr.Group | None:
    """Abre o armazém existente, ou ``None`` se a criação foi interrompida (``year`` ainda todo zero)."""
    try:
        g = zarr.open_group(str(path), mode="r+")
    except zarr.errors.GroupNotFoundError:
        return None
    if any(name not in g for name in _ARRAYS):
        return None
    if not g["year"][:].any() and not g["done"][:].any():
        return None
    return g


def create_annual_store(path: Path, years: list[int], size_px: int) -> zarr.Group:
    """Cria o armazém anual de um recorte, ou reabre o existente se os anos e a forma coincidem.

    Anos ou ``size_px`` diferentes num armazém existente levantam ``ValueError``.
    """
    path = Path(path)
    ys = np.asarray(years, dtype=np.int16)
    Y, S = len(ys), int(size_px)
    g = _open_complete(path) if path.exists() else None
    if g is not None:
        if not np.array_equal(g["year"][:], ys):
            raise ValueError(f"annual store {path} exists with different years")
        if g["feat"].shape != (Y, N_FEAT, S, S):
            raise ValueError(f"annual store {path} exists with shape {g['feat'].shape}, expected {(Y, N_FEAT, S, S)}")
        return g
    g = zarr.open_group(str(path), mode="w")
    g.create_array("feat", shape=(Y, N_FEAT, S, S), chunks=(1, N_FEAT, S, S), dtype=np.float16, fill_value=0)
    g.create_array("year", shape=(Y,), chunks=(max(Y, 1),), dtype=np.int16, fill_value=0)
    g.create_array("done", shape=(Y,), chunks=(max(Y, 1),), dtype=np.bool_, fill_value=False)
    g["year"][:] = ys
    return g


def write_annual_year(store: zarr.Group, y: int, feat: np.ndarray) -> None:
    """Grava o ano de índice ``y``; ``done[y]`` só vira True depois dos atributos."""
    if feat.shape != store["feat"].shape[1:]:
        raise ValueError(f"expected feat of shape {store['feat'].shape[1:]}, got {feat.shape}")
    store["feat"][y] = feat
    store["done"][y] = True
