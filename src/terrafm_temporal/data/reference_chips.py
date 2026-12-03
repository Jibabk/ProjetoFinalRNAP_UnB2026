"""Fichas RGB anuais de pontos de referência, para apoiar a interpretação manual (PLANO §3.4).

Usam a mediana anual das bandas do armazém ``paths.annual`` (``feat[Y,14,S,S]``, refletância). Cada ficha
mostra, por ano, a cor verdadeira (B04, B03, B02) e a falsa cor infravermelha (B08, B04, B03) numa janela ao
redor do ponto, com o pixel do ponto marcado. Não mostram rótulo do MapBiomas nem do modelo.
"""
from __future__ import annotations

import numpy as np

TRUE_COLOR = (3, 2, 1)   # B04, B03, B02 em S2_BANDS
FALSE_COLOR = (7, 3, 2)  # B08, B04, B03


def chip_window(row: int, col: int, half: int, size: int) -> tuple[int, int, int, int]:
    """Janela ``[r0:r1, c0:c1]`` de lado até ``2*half+1`` centrada em (row, col), cortada nas bordas do recorte."""
    return max(row - half, 0), min(row + half + 1, size), max(col - half, 0), min(col + half + 1, size)


def stretch(rgb: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """``rgb[...,3]`` float -> uint8 com corte linear em [lo, hi] por canal; 0 (sem dado) fica preto."""
    rgb = np.asarray(rgb, dtype=np.float32)
    out = np.clip((rgb - lo) / np.maximum(hi - lo, 1e-6), 0, 1)
    out[(rgb == 0).all(axis=-1)] = 0
    return (out * 255).round().astype(np.uint8)


def composites(feat: np.ndarray, bands: tuple[int, int, int]) -> np.ndarray:
    """``feat[Y,14,h,w]`` -> ``uint8[Y,h,w,3]`` com o mesmo corte (percentis 2–98 sobre todos os anos) em todos os anos.

    O corte comum deixa os anos comparáveis entre si: uma mudança de cor é mudança na superfície, não no realce.
    """
    rgb = np.moveaxis(np.asarray(feat, np.float32)[:, list(bands)], 1, -1)  # [Y,h,w,3]
    has = ~(rgb == 0).all(axis=-1)
    if not has.any():
        return np.zeros(rgb.shape, np.uint8)
    vals = rgb[has]  # [N,3]
    lo, hi = np.percentile(vals, 2, axis=0), np.percentile(vals, 98, axis=0)
    return stretch(rgb, lo, hi)
