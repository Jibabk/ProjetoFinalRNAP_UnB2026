"""Leitura do BDC S2-16D-2: busca STAC, mosaico por janela, máscara, doy e cubo Zarr (PLANO §3.2).

O cubo guarda o DN bruto (sem a escala 1e-4) na grade BDC_SM_V2, sem reprojetar.
Os COGs do BDC estão em int16, embora o STAC declare uint16; a conversão para uint16
passa sempre por :func:`to_dn_uint16`, que recusa valores negativos.
"""
from __future__ import annotations

import datetime as dt
import re
from pathlib import Path

import numpy as np
import pystac
import rasterio
import zarr
from pystac_client import Client
from rasterio.windows import Window

from terrafm_temporal.data.tiling import Grid

_ITEM_ID = re.compile(r"^S2-16D_V2_(\d{6})_(\d{8})$")
_EPOCH = dt.date(1970, 1, 1)
_N_BANDS = 12
_TOL_PX = 1e-3  # tolerância para considerar um deslocamento como inteiro (em pixels)


def search_items(bdc_cfg: dict, bbox_wgs84: tuple, start: str, end: str) -> list[pystac.Item]:
    """Itens da coleção do BDC que intersectam ``bbox_wgs84`` entre ``start`` e ``end`` (AAAA-MM-DD)."""
    search = Client.open(bdc_cfg["stac_url"]).search(
        collections=[bdc_cfg["collection"]],
        bbox=bbox_wgs84,
        datetime=f"{start}/{end}",
        method="GET",  # o STAC do BDC só anuncia GET
    )
    return list(search.items())


def group_by_date(items) -> dict[dt.date, dict[str, pystac.Item]]:
    """Agrupa por data (do id ``S2-16D_V2_<tile>_<AAAAMMDD>``) e depois por tile."""
    out: dict[dt.date, dict[str, pystac.Item]] = {}
    for it in items:
        m = _ITEM_ID.match(it.id)
        if m is None:
            raise ValueError(f"unexpected BDC item id: {it.id!r}")
        tile, ymd = m.groups()
        day = dt.datetime.strptime(ymd, "%Y%m%d").date()
        out.setdefault(day, {})[tile] = it
    return out


def _as_int(v: float, what: str) -> int:
    r = round(v)
    if abs(v - r) > _TOL_PX:
        raise ValueError(f"{what} is not a whole number of pixels: {v}")
    return int(r)


def read_mosaic(hrefs: list[str], bounds: tuple, grid: Grid, fill: int) -> np.ndarray:
    """Monta a matriz (H, W) de ``bounds`` a partir de COGs na grade ``grid``.

    De cada COG lê só a interseção com ``bounds`` e a coloca no deslocamento de pixel
    correspondente (exato, porque a grade é contínua). O que nenhum COG cobre fica com
    ``fill``. O dtype é o bruto dos COGs; dtypes diferentes levantam ``ValueError``.
    Deve rodar dentro de ``rasterio.Env(**bdc_cfg["gdal_env"])``.
    """
    if not hrefs:
        raise ValueError("no hrefs to read")
    res = grid.res
    xmin, ymin, xmax, ymax = bounds
    width = _as_int((xmax - xmin) / res, "bounds width")
    height = _as_int((ymax - ymin) / res, "bounds height")

    out: np.ndarray | None = None
    for href in hrefs:
        with rasterio.open(href) as src:
            if out is None:
                out = np.full((height, width), fill, dtype=src.dtypes[0])
            elif np.dtype(src.dtypes[0]) != out.dtype:
                raise ValueError(f"mixed dtype across COGs: {out.dtype} and {src.dtypes[0]} ({href})")
            if abs(src.res[0] - res) > 1e-6 or abs(src.res[1] - res) > 1e-6:
                raise ValueError(f"unexpected resolution {src.res} (grid: {res}) in {href}")

            sb = src.bounds
            left, right = max(xmin, sb.left), min(xmax, sb.right)
            bottom, top = max(ymin, sb.bottom), min(ymax, sb.top)
            if right <= left or top <= bottom:
                continue
            col_off = _as_int((left - src.transform.c) / res, "source column offset")
            row_off = _as_int((src.transform.f - top) / res, "source row offset")
            w = _as_int((right - left) / res, "overlap width")
            h = _as_int((top - bottom) / res, "overlap height")
            dst_col = _as_int((left - xmin) / res, "destination column offset")
            dst_row = _as_int((ymax - top) / res, "destination row offset")
            out[dst_row:dst_row + h, dst_col:dst_col + w] = src.read(1, window=Window(col_off, row_off, w, h))
    return out


def to_dn_uint16(a: np.ndarray) -> np.ndarray:
    """Converte int16 ou uint16 para uint16 sem perda; negativo levanta ``ValueError``."""
    if a.dtype not in (np.int16, np.uint16):
        raise TypeError(f"expected int16 or uint16, got {a.dtype}")
    if a.dtype == np.int16 and a.size and a.min() < 0:
        raise ValueError(f"negative DN found (min={int(a.min())}): cannot cast to uint16")
    return a.astype(np.uint16, copy=False)


def valid_mask(bands: np.ndarray, scl: np.ndarray, clearob: np.ndarray, invalid_scl: list[int]) -> np.ndarray:
    """Pixel válido: ``CLEAROB > 0``, SCL fora de ``invalid_scl`` e as 12 bandas > 0 (nodata = 0).

    ``bands`` tem forma [12, H, W]; ``scl`` e ``clearob``, [H, W].
    """
    if bands.ndim != 3 or bands.shape[0] != _N_BANDS:
        raise ValueError(f"bands must have shape [{_N_BANDS}, H, W], got {bands.shape}")
    return (clearob > 0) & ~np.isin(scl, invalid_scl) & (bands > 0).all(axis=0)


def doy_from_provenance(prov: np.ndarray) -> np.ndarray:
    """Dia do ano (int16) a partir de ``PROVENANCE``; fora de 1..366 vira -1."""
    p = prov.astype(np.int16)
    return np.where((p >= 1) & (p <= 366), p, np.int16(-1)).astype(np.int16)


def _days(d: dt.date) -> int:
    return (d - _EPOCH).days


def _open_complete(path: Path, days: np.ndarray) -> zarr.Group | None:
    """Abre o cubo existente, ou devolve ``None`` se a criação anterior foi interrompida.

    Criação interrompida: pasta sem grupo Zarr, algum dos cinco arrays ausente ou ``date``
    ainda todo zero (o eixo do tempo é a última coisa gravada). Nenhuma data foi baixada
    nesse estado, e o chamador recria o cubo. Com ``done`` marcado, nunca recria.
    """
    try:
        g = zarr.open_group(str(path), mode="r+")
    except zarr.errors.GroupNotFoundError:
        return None
    if any(name not in g for name in ("x", "valid", "doy", "date", "done")):
        return None
    if days.any() and not g["date"][:].any() and not g["done"][:].any():
        return None
    return g


def create_cube(path: Path, dates: list[dt.date], size_px: int) -> zarr.Group:
    """Cria o cubo Zarr de um recorte, ou reabre o existente se as datas e o lado coincidem.

    Layout (PLANO §3.2): ``x[T,12,S,S]`` uint16, ``valid[T,S,S]`` bool, ``doy[T,S,S]`` int16
    (preenchido com -1), ``date[T]`` int32 (dias desde 1970-01-01) e ``done[T]`` bool.
    O chunk é uma data. Datas ou lado diferentes num cubo existente levantam ``ValueError``.
    """
    path = Path(path)
    days = np.array([_days(d) for d in dates], dtype=np.int32)
    T, S = len(days), int(size_px)
    g = _open_complete(path, days) if path.exists() else None
    if g is not None:
        if not np.array_equal(g["date"][:], days):
            raise ValueError(f"cube {path} exists with a different date axis")
        if g["x"].shape != (T, _N_BANDS, S, S):
            raise ValueError(f"cube {path} exists with shape {g['x'].shape}, expected {(T, _N_BANDS, S, S)}")
        return g
    g = zarr.open_group(str(path), mode="w")
    g.create_array("x", shape=(T, _N_BANDS, S, S), chunks=(1, _N_BANDS, S, S), dtype=np.uint16, fill_value=0)
    g.create_array("valid", shape=(T, S, S), chunks=(1, S, S), dtype=np.bool_, fill_value=False)
    g.create_array("doy", shape=(T, S, S), chunks=(1, S, S), dtype=np.int16, fill_value=-1)
    g.create_array("date", shape=(T,), chunks=(max(T, 1),), dtype=np.int32, fill_value=0)
    g.create_array("done", shape=(T,), chunks=(max(T, 1),), dtype=np.bool_, fill_value=False)
    g["date"][:] = days
    return g


def write_date(group: zarr.Group, t: int, x: np.ndarray, valid: np.ndarray, doy: np.ndarray) -> None:
    """Grava a data ``t``; ``done[t]`` só vira True depois dos três arrays."""
    group["x"][t] = x
    group["valid"][t] = valid
    group["doy"][t] = doy
    group["done"][t] = True
