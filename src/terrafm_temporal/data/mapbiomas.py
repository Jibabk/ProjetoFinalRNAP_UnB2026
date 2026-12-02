"""MapBiomas Coleção 11: exportação pelo GEE e alinhamento aos recortes (PLANO §3.3).

O rótulo é de 30 m e o cubo é de 10 m. O alinhamento usa vizinho mais próximo: cada pixel de
30 m vira um bloco de 3x3 pixels de 10 m, sem suavização e sem informação nova.
"""
from __future__ import annotations

import os
import urllib.request
from pathlib import Path

import numpy as np
import rasterio
import zarr
from rasterio.enums import Resampling
from rasterio.warp import reproject

from terrafm_temporal.data.tiling import Grid, Recorte

_CHUNK = 1024 * 1024  # 1 MiB
_URL_TIMEOUT_S = 300  # espera máxima por leitura do socket no download do GEE
_TIFF_MAGIC = (b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+")  # TIFF e BigTIFF
SOURCE_RES_M = 30
NOTE = "nearest 30 m -> 10 m"


def export_extrema(mb_cfg: dict, bbox_wgs84: tuple, years: list[int], out_path: Path) -> Path:
    """Baixa as bandas ``classification_<ano>`` do asset do MapBiomas sobre ``bbox_wgs84`` (GEE).

    ``bbox_wgs84`` = (oeste, sul, leste, norte). O GeoTIFF sai na projeção e na grade nativas do
    asset, sem reamostrar no GEE. Se ``out_path`` já existe, devolve sem acessar a rede.
    O projeto do GEE vem da variável ``mb_cfg["ee_project_env"]``; sem ela, vale o do ``earthengine set_project``.
    """
    out_path = Path(out_path)
    if out_path.exists():
        return out_path
    import ee  # só aqui: os testes e o alinhamento não dependem do GEE

    ee.Initialize(project=os.environ.get(mb_cfg["ee_project_env"]) or None)
    bands = [f"{mb_cfg['band_prefix']}{y}" for y in years]
    image = ee.Image(mb_cfg["asset"]).select(bands)
    proj = image.select(0).projection().getInfo()  # {"crs": ..., "transform": [...]}: a grade nativa
    url = image.getDownloadURL(
        {
            "region": ee.Geometry.Rectangle(list(bbox_wgs84), geodesic=False),
            "crs": proj["crs"],
            "crs_transform": proj["transform"],
            "format": "GEO_TIFF",
        }
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    part = out_path.with_name(out_path.name + ".part")
    with urllib.request.urlopen(url, timeout=_URL_TIMEOUT_S) as resp, open(part, "wb") as f:  # TLS verificado
        while chunk := resp.read(_CHUNK):
            f.write(chunk)
    with open(part, "rb") as f:
        head = f.read(4)
    if head not in _TIFF_MAGIC:
        part.unlink()
        raise RuntimeError(f"GEE did not return a GeoTIFF for {out_path.name} (first bytes: {head!r})")
    part.replace(out_path)
    return out_path


def align_to_recorte(src_path: Path, recorte: Recorte, grid: Grid) -> np.ndarray:
    """Alinha todas as bandas de ``src_path`` ao recorte, por vizinho mais próximo.

    Devolve ``uint8[Y,S,S]`` (classe original) na grade de 10 m do recorte; o que o GeoTIFF não
    cobre, e o nodata de origem, ficam 0.
    """
    with rasterio.open(src_path) as src:
        out = np.zeros((src.count, grid.size_px, grid.size_px), dtype=np.uint8)
        reproject(
            source=rasterio.band(src, list(range(1, src.count + 1))),
            destination=out,
            src_nodata=src.nodata if src.nodata is not None else 0,
            dst_transform=recorte.transform,
            dst_crs=grid.crs,
            dst_nodata=0,
            resampling=Resampling.nearest,
        )
    return out


def forest_target(cls: np.ndarray) -> np.ndarray:
    """Alvo binário (int8): classe 3 (Formação Florestal) -> 1; 0 (nodata) -> -1; o resto -> 0.

    A Silvicultura (9) não é floresta nativa e vale 0.
    """
    out = np.zeros(cls.shape, dtype=np.int8)
    out[cls == 3] = 1
    out[cls == 0] = -1
    return out


def write_labels(path: Path, years: list[int], mb_class: np.ndarray, source: str = "") -> None:
    """Grava ``mb_class[Y,S,S]`` (uint8) e ``year[Y]`` (int16) num Zarr; ``source`` é o asset de origem."""
    if mb_class.ndim != 3 or mb_class.dtype != np.uint8:
        raise ValueError(f"mb_class must be uint8[Y,S,S], got {mb_class.dtype}{mb_class.shape}")
    if len(years) != mb_class.shape[0]:
        raise ValueError(f"{len(years)} years for {mb_class.shape[0]} layers")
    g = zarr.open_group(str(path), mode="w")
    y, s0, s1 = mb_class.shape
    g.create_array("mb_class", shape=mb_class.shape, chunks=(1, s0, s1), dtype=np.uint8, fill_value=0)
    g["mb_class"][:] = mb_class
    g.create_array("year", shape=(y,), chunks=(max(y, 1),), dtype=np.int16, fill_value=0)
    g["year"][:] = np.asarray(years, dtype=np.int16)
    g.attrs.update({"source": source, "source_res_m": SOURCE_RES_M, "note": NOTE})
