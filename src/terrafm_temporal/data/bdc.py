"""Leitura do BDC S2-16D-2: busca STAC, mosaico por janela, máscara, doy e cubo Zarr (PLANO §3.2).

O cubo guarda o DN bruto (sem a escala 1e-4) na grade BDC_SM_V2, sem reprojetar.
Os COGs do BDC estão em int16, embora o STAC declare uint16; a conversão para uint16
passa sempre por :func:`to_dn_uint16`, que recusa valores negativos. O dtype também pode variar
entre tiles de uma mesma composição (ex.: SCL uint8 num tile e int16 noutro, em 2017-05-09);
:func:`read_mosaic` promove para o tipo inteiro comum, sem perda.

Alguns COGs vêm sem georreferência (``crs=None``, ex.: B03 de 2017-06-10): :func:`read_mosaic`
herda CRS e transformação de uma banda irmã do mesmo item, se o tamanho for idêntico.
"""
from __future__ import annotations

import datetime as dt
import re
from collections.abc import Callable, Sequence
from contextlib import ExitStack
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


def _common_int_dtype(dtypes: list[np.dtype], hrefs: list[str]) -> np.dtype:
    """Tipo comum (``np.result_type``) de ``dtypes``; só aceita promoção sem perda, isto é, inteira.

    Dtypes iguais passam como estão. Com dtypes diferentes, um resultado que não seja inteiro
    (ex.: uint64 + int16 -> float64) perderia informação e levanta ``ValueError``; a mensagem cita
    os dtypes e o href do primeiro COG que diverge do primeiro.
    """
    first = np.dtype(dtypes[0])
    odd = next((i for i, d in enumerate(dtypes) if np.dtype(d) != first), None)
    if odd is None:
        return first
    common = np.result_type(*dtypes)
    if common.kind not in "iu":
        raise ValueError(
            f"mixed dtype across COGs: {first} and {np.dtype(dtypes[odd])} would promote to {common}, "
            f"which is lossy ({hrefs[odd]})"
        )
    return common


def _same_crs(a, b) -> bool:
    """CRS iguais, ou com o mesmo código EPSG: o WKT da grade e o ``EPSG:10857`` do COG não são ``==`` no GDAL."""
    return a == b or (a.to_epsg() is not None and a.to_epsg() == b.to_epsg())


def _check_grid(src, href: str, grid: Grid) -> None:
    """CRS igual ao da grade e resolução de ``grid.res``; senão ``ValueError``."""
    if not _same_crs(src.crs, grid.crs):
        raise ValueError(f"unexpected CRS {src.crs} (grid: BDC_SM_V2) in {href}")
    if abs(src.res[0] - grid.res) > 1e-6 or abs(src.res[1] - grid.res) > 1e-6:
        raise ValueError(f"unexpected resolution {src.res} (grid: {grid.res}) in {href}")


def _inherited_georef(href: str, src, candidates: Sequence[str], grid: Grid) -> tuple:
    """Transformação de um COG sem CRS, herdada do primeiro irmão georreferenciado de ``candidates``.

    Irmãos também sem CRS são pulados. O escolhido passa pelas checagens usuais (CRS e resolução
    da grade, alinhamento à origem da grade) e tem de ter exatamente a largura e a altura de ``src``;
    qualquer falha levanta ``ValueError``. Devolve ``(transform, bounds)``.
    """
    for cand in candidates:
        with rasterio.open(cand) as sib:
            if sib.crs is None:
                continue
            _check_grid(sib, cand, grid)
            if (sib.width, sib.height) != (src.width, src.height):
                raise ValueError(
                    f"{href} has no georeference and its size {(src.width, src.height)} differs from "
                    f"the sibling's {(sib.width, sib.height)} ({cand})"
                )
            _as_int((sib.transform.c - grid.origin_x) / grid.res, f"sibling column offset ({cand})")
            _as_int((grid.origin_y - sib.transform.f) / grid.res, f"sibling row offset ({cand})")
            return sib.transform, sib.bounds
    raise ValueError(f"{href} has no georeference and no georeferenced sibling was found")


def read_mosaic(
    hrefs: list[str],
    bounds: tuple,
    grid: Grid,
    fill: int,
    siblings: Callable[[str], Sequence[str]] | None = None,
    on_nogeo: Callable[[str], None] | None = None,
) -> np.ndarray:
    """Monta a matriz (H, W) de ``bounds`` a partir de COGs na grade ``grid``.

    De cada COG lê só a interseção com ``bounds`` e a coloca no deslocamento de pixel
    correspondente (exato, porque a grade é contínua). O que nenhum COG cobre fica com ``fill``.
    Todo COG com CRS precisa ter o CRS e a resolução da grade; senão levanta ``ValueError``.

    O dtype do resultado é o tipo inteiro comum (``np.result_type``) de **todos** os COGs de
    ``hrefs``, inclusive os que não intersectam ``bounds``: assim o dtype não depende da janela
    pedida. Exemplos: int16 + uint8 -> int16; int16 + uint16 -> int32 (valores preservados).
    Se a promoção não for inteira (ex.: uint64 + int16 -> float64), ou se ``fill`` não couber no
    tipo comum, levanta ``ValueError``. Deve rodar dentro de ``rasterio.Env(**bdc_cfg["gdal_env"])``.

    COG sem georreferência (``crs is None``): só com ``siblings`` (``href -> irmãos do mesmo item``,
    em ordem de preferência) ele herda a transformação do primeiro irmão georreferenciado de mesmo
    tamanho (a grade de pixels é a mesma) e ``on_nogeo(href)`` é chamado. Sem ``siblings``, ou sem
    irmão válido, levanta ``ValueError``. O irmão só é aberto para um COG que precisa dele.
    """
    if not hrefs:
        raise ValueError("no hrefs to read")
    res = grid.res
    xmin, ymin, xmax, ymax = bounds
    width = _as_int((xmax - xmin) / res, "bounds width")
    height = _as_int((ymax - ymin) / res, "bounds height")

    with ExitStack() as stack:
        srcs = [stack.enter_context(rasterio.open(h)) for h in hrefs]
        geo = []  # (transform, bounds) de cada COG: o próprio, ou o herdado do irmão
        for href, src in zip(hrefs, srcs):
            if src.crs is None:
                if siblings is None:
                    raise ValueError(f"{href} has no georeference (CRS is None) and no siblings were given")
                geo.append(_inherited_georef(href, src, siblings(href), grid))
                if on_nogeo is not None:
                    on_nogeo(href)
            else:
                _check_grid(src, href, grid)
                geo.append((src.transform, src.bounds))
        dtype = _common_int_dtype([np.dtype(src.dtypes[0]) for src in srcs], hrefs)
        if dtype.kind in "iu":
            info = np.iinfo(dtype)
            if not info.min <= fill <= info.max:
                raise ValueError(f"fill {fill} is not representable in {dtype} (COGs: {hrefs[0]} ...)")
        out = np.full((height, width), fill, dtype=dtype)

        for src, (transform, sb) in zip(srcs, geo):
            left, right = max(xmin, sb.left), min(xmax, sb.right)
            bottom, top = max(ymin, sb.bottom), min(ymax, sb.top)
            if right <= left or top <= bottom:
                continue
            col_off = _as_int((left - transform.c) / res, "source column offset")
            row_off = _as_int((transform.f - top) / res, "source row offset")
            w = _as_int((right - left) / res, "overlap width")
            h = _as_int((top - bottom) / res, "overlap height")
            dst_col = _as_int((left - xmin) / res, "destination column offset")
            dst_row = _as_int((ymax - top) / res, "destination row offset")
            out[dst_row:dst_row + h, dst_col:dst_col + w] = src.read(1, window=Window(col_off, row_off, w, h))
    return out


def to_dn_uint16(a: np.ndarray) -> np.ndarray:
    """Converte um array inteiro de qualquer largura para uint16 sem perda.

    Aceita int16/uint16 e também os tipos promovidos pelo mosaico (int32 etc.): vale o valor, não
    o dtype. Negativo levanta ``ValueError("negative DN ...")``; valor > 65535, também.
    Float levanta ``TypeError``.
    """
    if a.dtype.kind not in "iu":
        raise TypeError(f"expected an integer dtype, got {a.dtype}")
    if a.size:
        lo, hi = int(a.min()), int(a.max())
        if lo < 0:
            raise ValueError(f"negative DN found (min={lo}): cannot cast to uint16")
        if hi > np.iinfo(np.uint16).max:
            raise ValueError(f"DN above 65535 found (max={hi}): cannot cast to uint16")
    return a.astype(np.uint16, copy=False)


def clip_small_negative_dn(a: np.ndarray, clip_min: int) -> tuple[np.ndarray, int, int]:
    """Troca por 1 os DN em ``clip_min <= DN < 0`` (refletância entre -0,1 e 0) de uma banda.

    Decisão de 2026-12-01 (PLANO §3.2): o 1 é a menor refletância válida e mantém o pixel fora
    da regra de nodata = 0. Vale só para as 12 bandas, e deve rodar antes de :func:`valid_mask`.
    O que está abaixo de ``clip_min`` não é tocado: o :func:`to_dn_uint16` seguinte levanta
    ``ValueError("negative DN ...")``. Trabalha no dtype inteiro da entrada, sem convertê-lo
    (nada de cast para sem sinal antes do recorte) e sem alterar ``a``.

    Devolve ``(banda, n, minimo)``: ``n`` é o número de valores trocados e ``minimo`` o menor deles
    antes da troca (0 se ``n == 0``).
    """
    if a.dtype.kind not in "iu":
        raise TypeError(f"expected an integer dtype, got {a.dtype}")
    if clip_min > 0:
        raise ValueError(f"clip_min must be <= 0, got {clip_min}")
    if a.dtype.kind == "u" or not a.size:
        return a, 0, 0
    sel = (a >= clip_min) & (a < 0)
    n = int(sel.sum())
    if n == 0:
        return a, 0, 0
    lo = int(a[sel].min())
    out = a.copy()
    out[sel] = 1
    return out, n, lo


def valid_mask(bands: np.ndarray, scl: np.ndarray, clearob: np.ndarray, invalid_scl: list[int]) -> np.ndarray:
    """Pixel válido: ``CLEAROB > 0``, SCL fora de ``invalid_scl`` e as 12 bandas > 0 (nodata = 0).

    ``bands`` tem forma [12, H, W]; ``scl`` e ``clearob``, [H, W].
    """
    if bands.ndim != 3 or bands.shape[0] != _N_BANDS:
        raise ValueError(f"bands must have shape [{_N_BANDS}, H, W], got {bands.shape}")
    return (clearob > 0) & ~np.isin(scl, invalid_scl) & (bands > 0).all(axis=0)


def doy_from_provenance(prov: np.ndarray) -> np.ndarray:
    """Dia do ano (int16) a partir de ``PROVENANCE``; fora de 1..366 vira -1.

    O intervalo é checado no dtype de entrada, antes do cast para int16: um inteiro mais largo
    (ex.: int32 vindo da promoção do mosaico) não pode dar a volta (65537 -> 1).
    """
    out = np.full(prov.shape, -1, dtype=np.int16)
    ok = (prov >= 1) & (prov <= 366)
    out[ok] = prov[ok].astype(np.int16)
    return out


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
