"""Relatório por APP da F5 (PLANO §4.3 e §4.5): fração de floresta F_j por imóvel do CAR em um ano.

A unidade j é um imóvel do CAR (``cod_imovel``). Os pixels dela são os centros de pixel dentro do polígono,
nos recortes de ``test``. F_j é a fração de pixels preditos floresta entre os pixels da unidade com rótulo
do MapBiomas diferente de -1 no ano; a mesma máscara vale para o modelo e para a referência.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import zarr
from affine import Affine
from rasterio.features import rasterize

from terrafm_temporal.data.mapbiomas import forest_target
from terrafm_temporal.data.tiling import Grid


def _geoms(units):
    return list(zip(units["cod_imovel"].astype(str), units.geometry.values))


def unit_pixels(units, grid: Grid, recortes: pd.DataFrame) -> dict[str, list[tuple[str, np.ndarray, np.ndarray]]]:
    """Pixels de cada unidade nos recortes dados: ``{cod_imovel: [(recorte_id, linhas, colunas), ...]}``.

    ``recortes`` tem ``recorte_id``, ``row`` e ``col`` (os recortes de ``test``). Vale o centro do pixel dentro
    do polígono (``all_touched=False``). Toda unidade aparece no resultado, mesmo sem pixel (lista vazia).
    """
    s = grid.size_px
    out: dict[str, list] = {cod: [] for cod, _ in _geoms(units)}
    for rid, row, col in zip(recortes["recorte_id"], recortes["row"], recortes["col"]):
        rec = grid.recorte(int(row), int(col))
        if rec.id != rid:
            raise ValueError(f"recorte_id {rid!r} disagrees with its row/col ({rec.id!r})")
        xmin, ymin, xmax, ymax = rec.bounds
        for cod, geom in _geoms(units):
            gx0, gy0, gx1, gy1 = geom.bounds
            if gx1 < xmin or gx0 > xmax or gy1 < ymin or gy0 > ymax:
                continue
            mask = rasterize([(geom, 1)], out_shape=(s, s), transform=rec.transform, fill=0,
                             all_touched=False, dtype="uint8").astype(bool)
            rows, cols = np.nonzero(mask)
            if rows.size:
                out[cod].append((rid, rows, cols))
    return out


def outside_pixels(units, grid: Grid, recortes: pd.DataFrame) -> int:
    """Pixels de unidade (centro dentro do polígono, somados por unidade) que não caem em ``recortes``."""
    s, res = grid.size_px, grid.res
    known = set(zip(recortes["row"].astype(int), recortes["col"].astype(int)))
    total = 0
    for _, geom in _geoms(units):
        xmin, ymin, xmax, ymax = geom.bounds
        c0, c1 = math.floor((xmin - grid.origin_x) / res), math.ceil((xmax - grid.origin_x) / res)
        r0, r1 = math.floor((grid.origin_y - ymax) / res), math.ceil((grid.origin_y - ymin) / res)
        tr = Affine(res, 0, grid.origin_x + c0 * res, 0, -res, grid.origin_y - r0 * res)
        mask = rasterize([(geom, 1)], out_shape=(r1 - r0, c1 - c0), transform=tr, fill=0,
                         all_touched=False, dtype="uint8").astype(bool)
        rows, cols = np.nonzero(mask)
        keys = np.stack([(rows + r0) // s, (cols + c0) // s], axis=1)
        uniq, counts = np.unique(keys, axis=0, return_counts=True)
        total += int(sum(n for (r, c), n in zip(map(tuple, uniq.tolist()), counts) if (r, c) not in known))
    return total


def overlap_pixels(pixels: dict) -> int:
    """Número de pixels (recorte, linha, coluna) que pertencem a mais de uma unidade."""
    seen: dict[str, np.ndarray] = {}
    for entries in pixels.values():
        for rid, rows, cols in entries:
            seen.setdefault(rid, []).append(rows.astype(np.int64) * 1_000_000 + cols)
    n = 0
    for keys in seen.values():
        _, counts = np.unique(np.concatenate(keys), return_counts=True)
        n += int((counts > 1).sum())
    return n


def _year_index(years, year: int, what: str) -> int:
    years = [int(y) for y in years]
    if year not in years:
        raise ValueError(f"year {year} not in {what} years {years}")
    return years.index(year)


def unit_fraction(pixels: dict, pred_dir: Path, labels_dir: Path, year: int) -> pd.DataFrame:
    """``cod_imovel``, ``n_px``, ``f_model`` e ``f_ref`` por unidade, em ``year``.

    ``n_px`` conta os pixels da unidade com rótulo do MapBiomas ≠ -1; ``f_model`` e ``f_ref`` são NaN quando
    ``n_px`` é 0. ``pred_dir`` tem ``<id>.zarr`` com ``yhat[Y,S,S]`` e ``year``; ``labels_dir``, ``mb_class`` e ``year``.
    """
    cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def load(rid: str):
        if rid not in cache:
            p = zarr.open_group(str(Path(pred_dir) / f"{rid}.zarr"), mode="r")
            lab = zarr.open_group(str(Path(labels_dir) / f"{rid}.zarr"), mode="r")
            yhat = np.asarray(p["yhat"][_year_index(p["year"][:], year, f"prediction {rid}")]).astype(bool)
            forest = forest_target(np.asarray(lab["mb_class"][_year_index(lab["year"][:], year, f"label {rid}")]))
            if yhat.shape != forest.shape:
                raise RuntimeError(f"prediction and label shapes differ for {rid}: {yhat.shape} vs {forest.shape}")
            cache[rid] = (yhat, forest)
        return cache[rid]

    rows = []
    for cod, entries in pixels.items():
        n = hit_model = hit_ref = 0
        for rid, r, c in entries:
            yhat, forest = load(rid)
            f = forest[r, c]
            ok = f != -1  # máscara comum ao modelo e à referência
            n += int(ok.sum())
            hit_model += int(yhat[r, c][ok].sum())
            hit_ref += int((f[ok] == 1).sum())
        rows.append({"cod_imovel": cod, "n_px": n,
                     "f_model": hit_model / n if n else float("nan"),
                     "f_ref": hit_ref / n if n else float("nan")})
    return pd.DataFrame(rows, columns=["cod_imovel", "n_px", "f_model", "f_ref"])


def app_metrics(df: pd.DataFrame, lambdas: list[float], min_px: int) -> dict:
    """Métricas de APP (§4.5) sobre as unidades com ``n_px >= min_px`` (e ao menos 1 pixel válido).

    Devolve ``mae`` (|F_j - F_j^ref| médio; ``None`` sem unidades), ``n_units``, ``n_excluded``, ``excluded``
    (``no_valid_px`` e ``below_min_px``) e, por λ (chave ``str(λ)``), ``agree`` (fração de unidades com
    ``(F_j < λ) == (F_j^ref < λ)``), ``n_alert_model`` e ``n_alert_ref``. λ é fixo, não é ajustado.
    """
    keep = df["n_px"] >= max(int(min_px), 1)
    d = df[keep]
    excluded = {"no_valid_px": int((df["n_px"] == 0).sum()),
                "below_min_px": int(((df["n_px"] > 0) & (df["n_px"] < min_px)).sum())}
    out = {"mae": float((d["f_model"] - d["f_ref"]).abs().mean()) if len(d) else None,
           "n_units": int(len(d)), "n_excluded": int((~keep).sum()), "excluded": excluded, "lambdas": {}}
    for lam in lambdas:
        am, ar = d["f_model"] < lam, d["f_ref"] < lam
        out["lambdas"][str(lam)] = {"agree": float((am == ar).mean()) if len(d) else None,
                                    "n_alert_model": int(am.sum()), "n_alert_ref": int(ar.sum())}
    return out
