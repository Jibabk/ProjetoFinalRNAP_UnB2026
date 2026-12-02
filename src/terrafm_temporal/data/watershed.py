"""Delimitação de bacia a partir de um MDE, em numpy puro (PLANO §3.5).

Preenchimento de depressões (Priority-Flood+ε, Barnes et al., 2014), direção de fluxo D8,
acumulação e máscara de montante. Todas as funções recebem e devolvem arrays numpy,
com a linha 0 ao norte. Só usa ``heapq`` da biblioteca padrão: sem scipy nem outras dependências.
"""
from __future__ import annotations

import heapq

import numpy as np

# (dlinha, dcoluna) dos 8 vizinhos, a partir do norte e no sentido horário.
D8_OFFSETS = ((-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1))


def priority_flood_fill(dem: np.ndarray, eps: float = 1e-3) -> np.ndarray:
    """Preenche depressões pelo Priority-Flood+ε.

    As bordas entram num heap pela altitude; sai a célula mais baixa e cada vizinho ainda
    não visitado recebe ``max(dem_vizinho, z_atual + eps)``. O resultado é >= ``dem`` e
    toda célula interior tem um vizinho estritamente mais baixo.
    """
    dem = np.asarray(dem, dtype=np.float64)
    if np.isnan(dem).any():
        raise ValueError("dem contains NaN")
    n_rows, n_cols = dem.shape
    z = dem.ravel().tolist()
    out = list(z)
    visited = bytearray(n_rows * n_cols)

    heap: list[tuple[float, int]] = []
    for r in range(n_rows):
        for c in range(n_cols):
            if r in (0, n_rows - 1) or c in (0, n_cols - 1):
                i = r * n_cols + c
                visited[i] = 1
                heap.append((z[i], i))
    heapq.heapify(heap)

    while heap:
        zc, i = heapq.heappop(heap)
        r, c = divmod(i, n_cols)
        for dr, dc in D8_OFFSETS:
            rr, cc = r + dr, c + dc
            if 0 <= rr < n_rows and 0 <= cc < n_cols:
                j = rr * n_cols + cc
                if not visited[j]:
                    visited[j] = 1
                    out[j] = max(z[j], zc + eps)
                    heapq.heappush(heap, (out[j], j))
    return np.array(out).reshape(n_rows, n_cols)


def d8_flow_dir(filled: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """Direção D8 (int8): índice em ``D8_OFFSETS`` da maior declividade; -1 se nenhum vizinho é mais baixo.

    A distância das diagonais é ``hypot(dx, dy)``. Num MDE preenchido, só as células da borda
    podem ficar com -1.
    """
    filled = np.asarray(filled, dtype=np.float64)
    n_rows, n_cols = filled.shape
    padded = np.full((n_rows + 2, n_cols + 2), np.nan)
    padded[1:-1, 1:-1] = filled
    slopes = np.full((8, n_rows, n_cols), -np.inf)
    for k, (dr, dc) in enumerate(D8_OFFSETS):
        dist = np.hypot(dc * dx, dr * dy)
        neighbour = padded[1 + dr:1 + dr + n_rows, 1 + dc:1 + dc + n_cols]
        with np.errstate(invalid="ignore"):
            slope = (filled - neighbour) / dist
        slopes[k] = np.where(np.isnan(slope), -np.inf, slope)  # vizinho fora da grade não conta
    best = slopes.argmax(axis=0)
    best_slope = np.take_along_axis(slopes, best[None], axis=0)[0]
    return np.where(best_slope > 0, best, -1).astype(np.int8)


def _downstream(dirs: np.ndarray) -> np.ndarray:
    """Índice linear da célula de jusante de cada célula (-1 se não escoa)."""
    n_rows, n_cols = dirs.shape
    rr, cc = np.mgrid[0:n_rows, 0:n_cols]
    offs = np.array(D8_OFFSETS)
    d = dirs.astype(np.int64)
    down = (rr + offs[d.clip(0), 0]) * n_cols + (cc + offs[d.clip(0), 1])
    return np.where(dirs >= 0, down, -1).ravel()


def flow_accumulation(dirs: np.ndarray) -> np.ndarray:
    """Número de células que escoam por cada célula, incluindo ela mesma (int64)."""
    down = _downstream(dirs)
    n = down.size
    indeg = np.bincount(down[down >= 0], minlength=n)
    acc = np.ones(n, dtype=np.int64)
    down_l, indeg_l, acc_l = down.tolist(), indeg.tolist(), acc.tolist()
    stack = [i for i in range(n) if indeg_l[i] == 0]
    while stack:
        i = stack.pop()
        j = down_l[i]
        if j >= 0:
            acc_l[j] += acc_l[i]
            indeg_l[j] -= 1
            if indeg_l[j] == 0:
                stack.append(j)
    return np.array(acc_l, dtype=np.int64).reshape(dirs.shape)


def snap_pour_point(acc: np.ndarray, rc: tuple[int, int], radius: int) -> tuple[int, int]:
    """Célula de maior acumulação na janela quadrada de raio ``radius`` (em células) ao redor de ``rc``."""
    r, c = rc
    r0, r1 = max(r - radius, 0), min(r + radius + 1, acc.shape[0])
    c0, c1 = max(c - radius, 0), min(c + radius + 1, acc.shape[1])
    window = acc[r0:r1, c0:c1]
    i, j = np.unravel_index(int(window.argmax()), window.shape)
    return int(r0 + i), int(c0 + j)


def upstream_mask(dirs: np.ndarray, rc: tuple[int, int]) -> np.ndarray:
    """Máscara booleana das células que escoam até ``rc`` (inclusive)."""
    n_cols = dirs.shape[1]
    down = _downstream(dirs)
    order = np.argsort(down, kind="stable")
    sorted_down = down[order]
    first = np.searchsorted(sorted_down, np.arange(down.size), side="left")
    last = np.searchsorted(sorted_down, np.arange(down.size), side="right")
    mask = np.zeros(down.size, dtype=bool)
    root = rc[0] * n_cols + rc[1]
    mask[root] = True
    stack = [root]
    while stack:
        i = stack.pop()
        for j in order[first[i]:last[i]].tolist():
            if not mask[j]:
                mask[j] = True
                stack.append(j)
    return mask.reshape(dirs.shape)
