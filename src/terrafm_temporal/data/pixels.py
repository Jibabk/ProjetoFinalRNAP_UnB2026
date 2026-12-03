"""Séries anuais por pixel e amostras de treino da B2, a TempCNN (PLANO §4.4; F4).

Entrada de B2: para cada pixel e ano, as 23 composições do ano em ordem de data, com 14 canais:
12 bandas em refletância (DN × 1e-4), NDVI = (B08 − B04)/(B08 + B04) e a flag ``valid`` (1/0).
Um passo inválido tem os 13 primeiros canais em 0 e a flag em 0; não há interpolação.
"""
from __future__ import annotations

import time

import numpy as np
import zarr

from terrafm_temporal.data.annual import SCALE, _B04, _B08, _normalized_diff, years_of_days
from terrafm_temporal.data.dataset import TokenDataset
from terrafm_temporal.utils import repo_path

N_STEPS = 23  # composições de 16 dias por ano
N_CH = 14  # 12 bandas + NDVI + flag de validade
_SPLITS = ("train", "val")  # o test nunca é lido aqui


def year_series(x: np.ndarray, valid: np.ndarray, days: np.ndarray, years: list[int]) -> np.ndarray:
    """``x uint16[T,12,...]``, ``valid bool[T,...]``, ``days int32[T]`` -> ``float16[Y,23,14,...]``.

    O ano de cada passo vem de ``days`` (não da posição) e os passos saem em ordem de data.
    Ano com número de datas diferente de 23 levanta ``ValueError``.
    """
    days = np.asarray(days)
    if x.ndim < 2 or x.shape[1] != 12 or valid.shape != (x.shape[0],) + x.shape[2:] or len(days) != x.shape[0]:
        raise ValueError(f"inconsistent shapes: x {x.shape}, valid {valid.shape}, days {days.shape}")
    day_year = years_of_days(days)
    out = np.zeros((len(years), N_STEPS, N_CH) + x.shape[2:], dtype=np.float16)
    for k, y in enumerate(years):
        sel = np.flatnonzero(day_year == y)
        if sel.size != N_STEPS:
            raise ValueError(f"year {y} has {sel.size} dates, expected {N_STEPS}")
        sel = sel[np.argsort(days[sel], kind="stable")]
        ok = valid[sel][:, None]  # [23,1,...]
        refl = x[sel].astype(np.float32) * SCALE
        ndvi = _normalized_diff(refl[:, _B08], refl[:, _B04])[:, None]
        feat = np.concatenate([refl, ndvi, np.ones_like(ndvi)], axis=1)  # [23,14,...]
        out[k] = np.where(ok, feat, 0.0).astype(np.float16)  # passo inválido: tudo 0, inclusive a flag
    return out


def sample_pixels(forest: np.ndarray, n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Sorteia até ``n`` pixels sem reposição, entre os que têm algum ano com rótulo ≠ −1.

    ``forest int8[Y,S,S]`` -> (``rows``, ``cols``), em ordem crescente de posição.
    """
    flat = np.flatnonzero((forest != -1).any(axis=0).ravel())
    if flat.size > n:
        flat = np.sort(rng.choice(flat, size=n, replace=False))
    return np.divmod(flat, forest.shape[-1])


def build_samples(data_cfg: dict, split: str, aoi: str, n_per_recorte: int, seed: int, on_recorte=None) -> dict:
    """Amostra ``n_per_recorte`` pixels de cada recorte de ``split`` e monta as séries anuais.

    Devolve ``x float16[P,Y,23,14]``, ``y int8[P,Y]``, ``recorte_id``, ``row``, ``col`` e ``years``.
    ``on_recorte(rid, n, segundos)`` é chamado ao fim de cada recorte.
    """
    if split not in _SPLITS:
        raise ValueError(f"split must be one of {_SPLITS}, got {split!r}")
    cube_dir = repo_path(data_cfg["paths"]["cube_mini" if aoi == "mini" else "cube"])
    ds = TokenDataset(data_cfg, split, aoi)
    if len(ds) == 0:
        raise RuntimeError(f"no recortes for split={split!r} aoi={aoi!r}")
    rng = np.random.default_rng(seed)
    xs, ys, rids, rows_all, cols_all = [], [], [], [], []
    years_ref = None
    for i, rid in enumerate(ds.ids):
        t0 = time.monotonic()
        forest = ds.forest_of(i).numpy()
        rows, cols = sample_pixels(forest, n_per_recorte, rng)
        cube = zarr.open_group(str(cube_dir / f"{rid}.zarr"), mode="r")
        days = cube["date"][:]
        years = sorted(int(y) for y in np.unique(years_of_days(days)))
        if forest.shape[0] != len(years):
            raise ValueError(f"{rid}: {forest.shape[0]} label years but {len(years)} years in the cube")
        if years_ref is None:
            years_ref = years
        elif years != years_ref:
            raise ValueError(f"{rid}: years {years} differ from {years_ref}")
        x = cube["x"][:][:, :, rows, cols]  # [T,12,P]: só os pixels sorteados entram na série
        valid = cube["valid"][:][:, rows, cols]  # [T,P]
        xs.append(year_series(x, valid, days, years).transpose(3, 0, 1, 2))  # [P,Y,23,14]
        ys.append(forest[:, rows, cols].T)
        rids += [rid] * len(rows)
        rows_all.append(rows)
        cols_all.append(cols)
        if on_recorte is not None:
            on_recorte(rid, len(rows), time.monotonic() - t0)
    return {"x": np.concatenate(xs).astype(np.float16), "y": np.concatenate(ys).astype(np.int8),
            "recorte_id": np.array(rids), "row": np.concatenate(rows_all).astype(np.int16),
            "col": np.concatenate(cols_all).astype(np.int16), "years": np.array(years_ref, np.int16)}
