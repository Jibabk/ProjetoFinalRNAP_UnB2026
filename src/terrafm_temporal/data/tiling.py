"""Grade de recortes alinhada à grade BDC_SM_V2 (PLANO §3).

Os recortes têm ``size_px`` x ``size_px`` pixels de 10 m e começam na origem da
grade do BDC, de modo que cada recorte coincide com uma janela inteira dos COGs,
sem reprojetar o cubo. A linha cresce para o sul e a coluna para o leste.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from geopandas import GeoDataFrame
from rasterio.crs import CRS
from rasterio.transform import Affine
from shapely.geometry import box


@dataclass(frozen=True)
class Recorte:
    """Um recorte da grade. ``bounds`` = (xmin, ymin, xmax, ymax) no CRS da grade.

    ``res`` é o tamanho do pixel em metros, usado só para montar ``transform``.
    """

    row: int
    col: int
    bounds: tuple[float, float, float, float]
    res: float

    @property
    def id(self) -> str:
        return f"r{self.row:03d}c{self.col:03d}"

    @property
    def transform(self) -> Affine:
        return Affine(self.res, 0, self.bounds[0], 0, -self.res, self.bounds[3])


@dataclass(frozen=True)
class Grid:
    """Grade regular de recortes: origem NW, resolução ``res`` e lado ``size_px``."""

    crs_wkt: str
    origin_x: float
    origin_y: float
    res: float
    size_px: int

    @classmethod
    def from_config(cls, data_cfg: dict) -> "Grid":
        g = data_cfg["bdc"]["grid"]
        return cls(
            crs_wkt=g["crs_wkt"],
            origin_x=float(g["origin_x"]),
            origin_y=float(g["origin_y"]),
            res=float(g["res"]),
            size_px=int(data_cfg["tiling"]["recorte_px"]),
        )

    @property
    def crs(self) -> CRS:
        return CRS.from_wkt(self.crs_wkt)

    @property
    def _side_m(self) -> float:
        return self.size_px * self.res

    def recorte(self, row: int, col: int) -> Recorte:
        xmin = self.origin_x + col * self._side_m
        ymax = self.origin_y - row * self._side_m
        return Recorte(row, col, (xmin, ymax - self._side_m, xmin + self._side_m, ymax), self.res)

    def recorte_at(self, x: float, y: float) -> Recorte:
        """Recorte que contém (x, y); o canto NW pertence ao recorte (``floor``)."""
        col = math.floor((x - self.origin_x) / self._side_m)
        row = math.floor((self.origin_y - y) / self._side_m)
        return self.recorte(row, col)

    def recortes_intersecting(self, geom) -> list[Recorte]:
        """Recortes cuja área intersecta ``geom``, ordenados por (row, col).

        Só conta interseção de área: tocar na borda não conta.
        """
        xmin, ymin, xmax, ymax = geom.bounds
        col0 = math.floor((xmin - self.origin_x) / self._side_m)
        col1 = math.ceil((xmax - self.origin_x) / self._side_m) - 1
        row0 = math.floor((self.origin_y - ymax) / self._side_m)
        row1 = math.ceil((self.origin_y - ymin) / self._side_m) - 1
        out = []
        for row in range(row0, row1 + 1):
            for col in range(col0, col1 + 1):
                r = self.recorte(row, col)
                if geom.intersection(box(*r.bounds)).area > 0:
                    out.append(r)
        return out


def to_grid_crs(gdf: GeoDataFrame, grid: Grid) -> GeoDataFrame:
    """Reprojeta ``gdf`` para o CRS da grade."""
    return gdf.to_crs(grid.crs_wkt)


def assign_splits(recortes: list[Recorte], test_zone, val_frac: float, block_recortes: int, seed: int) -> pd.DataFrame:
    """Divide os recortes em treino, validação e teste (PLANO §3.3).

    - ``test``: o recorte tem interseção de área com ``test_zone`` (geometria shapely no CRS da grade).
    - ``block``: ``b<linha//bloco><coluna//bloco>``, com ``block_recortes`` x ``block_recortes`` recortes.
    - ``val``: blocos sem nenhum recorte de teste são embaralhados com ``default_rng(seed)`` e entram
      inteiros em ``val`` até ``val`` somar pelo menos ``val_frac`` dos recortes que não são de teste.
      Os demais recortes ficam em ``train``.
    """
    df = pd.DataFrame(
        {
            "recorte_id": [r.id for r in recortes],
            "row": [r.row for r in recortes],
            "col": [r.col for r in recortes],
            "x_min": [r.bounds[0] for r in recortes],
            "y_max": [r.bounds[3] for r in recortes],
            "split": "train",
            "block": [f"b{r.row // block_recortes:03d}{r.col // block_recortes:03d}" for r in recortes],
        }
    )
    is_test = np.array([test_zone.intersection(box(*r.bounds)).area > 0 for r in recortes], dtype=bool)
    df.loc[is_test, "split"] = "test"

    n_val_target = val_frac * int((~is_test).sum())
    candidates = sorted(set(df["block"]) - set(df.loc[is_test, "block"]))  # ordenado: independe da ordem de entrada
    order = np.random.default_rng(seed).permutation(len(candidates))
    val_blocks, n_val = [], 0
    for k in order:
        if n_val >= n_val_target:
            break
        val_blocks.append(candidates[k])
        n_val += int((df["block"] == candidates[k]).sum())
    df.loc[df["block"].isin(val_blocks), "split"] = "val"
    return df
