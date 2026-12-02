"""Estratos de trajetória e sorteio dos pontos de referência (PLANO §3.4).

Os estratos saem da série anual do MapBiomas (classes originais, 30 m reamostrados a 10 m). O sorteio é
estratificado, sobretudo nas Posses, e completado com recortes de validação quando um estrato fica
abaixo da cota. Os anos y2017..y2025 e a coluna ``fonte`` do CSV ficam vazios: a interpretação é manual.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from rasterio.warp import transform

from terrafm_temporal.data.tiling import Grid

FOREST, SILVICULTURE = 3, 9
OBS_VAL = "completado com recorte de validação"


def trajectory_strata(
    cls: np.ndarray, years: list[int], gain_years: tuple[int, int], silviculture_min_years: int
) -> np.ndarray:
    """Estrato de trajetória de cada pixel; ``cls`` é uint8 ``[Y,...]`` e o resultado tem a forma de ``cls[0]``.

    Vale a primeira regra que casar: nodata em algum ano -> ``nenhum``; silvicultura (9) em pelo menos
    ``silviculture_min_years`` anos -> ``silvicultura``; floresta (3) em todos os anos -> ``floresta_estavel``;
    nunca 3 nem 9 -> ``nao_floresta_estavel``; não-floresta no primeiro ano, floresta no último e a última
    transição para floresta num ano de ``gain_years`` (extremos incluídos) -> ``ganho``; floresta no primeiro
    ano e não no último -> ``perda``; o resto -> ``nenhum``.
    """
    cls = np.asarray(cls)
    if cls.shape[0] != len(years) or len(years) < 2:
        raise ValueError(f"need >= 2 years matching cls.shape[0], got {len(years)} years for {cls.shape[0]} layers")
    is_forest = cls == FOREST
    n_forest = is_forest.sum(axis=0)
    n_silv = (cls == SILVICULTURE).sum(axis=0)

    # ano da última transição de não-floresta para floresta (só vale onde existe alguma)
    trans = is_forest[1:] & ~is_forest[:-1]
    last = trans.shape[0] - 1 - np.argmax(trans[::-1], axis=0)
    last_year = np.asarray(years)[1:][last]
    gain = (~is_forest[0]) & is_forest[-1] & trans.any(axis=0) & (last_year >= gain_years[0]) & (last_year <= gain_years[1])

    conds = [
        (cls == 0).any(axis=0),
        n_silv >= silviculture_min_years,
        n_forest == len(years),
        (n_forest == 0) & (n_silv == 0),
        gain,
        is_forest[0] & ~is_forest[-1],
    ]
    choices = ["nenhum", "silvicultura", "floresta_estavel", "nao_floresta_estavel", "ganho", "perda"]
    return np.select(conds, choices, default="nenhum")


def _drop_near(xy: np.ndarray, idx: np.ndarray, point: np.ndarray, min_spacing_m: float):
    """Tira de ``xy``/``idx`` os candidatos a menos de ``min_spacing_m`` de ``point``."""
    keep = np.hypot(xy[:, 0] - point[0], xy[:, 1] - point[1]) >= min_spacing_m
    return xy[keep], idx[keep]


def _pick(xy: np.ndarray, n: int, min_spacing_m: float, taken: list[np.ndarray], rng: np.random.Generator) -> list[int]:
    """Índices de até ``n`` candidatos, sorteados um a um, a ``min_spacing_m`` de todos os já escolhidos."""
    idx = rng.permutation(len(xy))
    pool = xy[idx]
    for p in taken:
        pool, idx = _drop_near(pool, idx, p, min_spacing_m)
    chosen: list[int] = []
    while len(chosen) < n and len(idx):
        chosen.append(int(idx[0]))
        point = pool[0]
        taken.append(point)
        pool, idx = _drop_near(pool[1:], idx[1:], point, min_spacing_m)
    return chosen


def sample_points(candidates: pd.DataFrame, quotas: dict[str, int], min_spacing_m: float, seed: int) -> pd.DataFrame:
    """Sorteia os pontos de cada estrato, primeiro em ``posses`` e depois em ``val``, até a cota.

    ``candidates`` tem ``x, y, estrato, regiao`` (``regiao`` em {``posses``, ``val``}) e as coordenadas num CRS
    em metros. A distância mínima vale entre todos os pontos escolhidos, de qualquer estrato. Se não houver
    candidatos para completar a cota, devolve menos pontos (não falha). O resultado tem as colunas de
    entrada mais ``id`` (``P001``...), na ordem de ``quotas`` e, dentro do estrato, ``posses`` antes de ``val``.
    """
    rng = np.random.default_rng(seed)
    taken: list[np.ndarray] = []
    parts = []
    for estrato, quota in quotas.items():
        n_left = int(quota)
        for regiao in ("posses", "val"):
            sub = candidates[(candidates["estrato"] == estrato) & (candidates["regiao"] == regiao)]
            if n_left <= 0 or sub.empty:
                continue
            chosen = _pick(sub[["x", "y"]].to_numpy(float), n_left, min_spacing_m, taken, rng)
            parts.append(sub.iloc[chosen])
            n_left -= len(chosen)
    out = pd.concat(parts, ignore_index=True) if parts else candidates.iloc[:0].copy().reset_index(drop=True)
    out["id"] = [f"P{i:03d}" for i in range(1, len(out) + 1)]
    return out


def to_reference_table(points: pd.DataFrame, grid: Grid, years: list[int]) -> pd.DataFrame:
    """Tabela do §3.4: ``id, lon, lat, estrato, y<ano>..., fonte, obs``.

    ``lon``/``lat`` em WGS84 (6 casas). Os anos e ``fonte`` ficam vazios; ``obs`` marca os pontos
    completados com recorte de validação.
    """
    lon, lat = transform(grid.crs, "EPSG:4326", points["x"].tolist(), points["y"].tolist())
    ids = points["id"].tolist() if "id" in points.columns else [f"P{i:03d}" for i in range(1, len(points) + 1)]
    t = pd.DataFrame({"id": ids, "lon": np.round(lon, 6), "lat": np.round(lat, 6), "estrato": points["estrato"].tolist()})
    for y in years:
        t[f"y{y}"] = np.nan
    t["fonte"] = pd.Series([None] * len(t), dtype=object)
    t["obs"] = np.where(points["regiao"].to_numpy() == "val", OBS_VAL, "")
    return t


def write_reference_csv(df: pd.DataFrame, path: Path) -> None:
    """Grava o CSV; se ``path`` já existe, levanta ``FileExistsError`` (o aluno pode já tê-lo preenchido)."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"{path} already exists; refusing to overwrite manual labels")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "x", encoding="utf-8", newline="") as f:
        df.to_csv(f, index=False)
