"""Armazém de tokens do TerraFM-B por recorte e estatísticas por patch (PLANO §4.1).

O token ``k`` corresponde ao patch da linha ``k // n`` e da coluna ``k % n`` (``n = S / patch_px``),
contadas do canto superior esquerdo do recorte: a ordem do ``patch_embed`` do ViT.
Layout do Zarr: ``tokens[T,N,D]`` float16 (chunk de uma data), ``token_valid[T,N]`` bool,
``token_doy[T,N]`` int16 (-1 sem dado), ``date[T]`` int32 e ``done[T]`` bool.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import zarr

_ARRAYS = ("tokens", "token_valid", "token_doy", "date", "done")


def _patches(a: np.ndarray, patch_px: int) -> np.ndarray:
    """Reorganiza ``a[T,S,S]`` em ``[T, S/p, p, S/p, p]``; ``S % patch_px != 0`` levanta ``ValueError``."""
    if a.ndim != 3 or a.shape[1] != a.shape[2]:
        raise ValueError(f"expected an array of shape [T, S, S], got {a.shape}")
    T, S, _ = a.shape
    if S % patch_px != 0:
        raise ValueError(f"size {S} is not a multiple of patch_px {patch_px}")
    n = S // patch_px
    return a.reshape(T, n, patch_px, n, patch_px)


def token_validity(valid: np.ndarray, patch_px: int, min_frac: float) -> np.ndarray:
    """``valid[T,S,S]`` bool -> ``bool[T,(S/p)²]``: fração de pixels válidos do patch >= ``min_frac``."""
    p = _patches(valid, patch_px)
    frac = p.mean(axis=(2, 4))  # reduz o eixo 2 e depois o 4 (equivale à média conjunta)
    T = valid.shape[0]
    return (frac >= min_frac).reshape(T, -1)


def token_doy(doy: np.ndarray, valid: np.ndarray, patch_px: int) -> np.ndarray:
    """Dia do ano do token: mediana de ``doy`` nos pixels válidos do patch com ``doy >= 1``.

    Arredonda com ``np.rint`` (empate vai ao par); -1 se o patch não tem nenhum pixel assim.
    Devolve ``int16[T,(S/p)²]``.
    """
    if doy.shape != valid.shape:
        raise ValueError(f"doy {doy.shape} and valid {valid.shape} must have the same shape")
    sel = valid & (doy >= 1)
    vals = np.where(sel, doy.astype(np.float32), np.nan)
    p = _patches(vals, patch_px)
    T = doy.shape[0]
    flat = p.transpose(0, 1, 3, 2, 4).reshape(T, -1, patch_px * patch_px)  # [T, N, p*p], N em ordem linha/coluna
    has = sel.reshape(T, doy.shape[1] // patch_px, patch_px, -1, patch_px).any(axis=(2, 4)).reshape(T, -1)
    out = np.full(has.shape, -1, dtype=np.int16)
    if has.any():
        med = np.nanmedian(flat[has], axis=1)
        out[has] = np.rint(med).astype(np.int16)
    return out


def _open_complete(path: Path, days: np.ndarray) -> zarr.Group | None:
    """Abre o armazém existente, ou devolve ``None`` se a criação anterior foi interrompida.

    Criação interrompida: pasta sem grupo Zarr, array ausente ou ``date`` ainda todo zero
    (o eixo do tempo é a última coisa gravada). Nenhuma data foi gravada nesse estado.
    """
    try:
        g = zarr.open_group(str(path), mode="r+")
    except zarr.errors.GroupNotFoundError:
        return None
    if any(name not in g for name in _ARRAYS):
        return None
    if days.any() and not g["date"][:].any() and not g["done"][:].any():
        return None
    return g


def create_token_store(path: Path, days: np.ndarray, n_tokens: int, dim: int) -> zarr.Group:
    """Cria o armazém de tokens de um recorte, ou reabre o existente se o eixo de datas e a forma coincidem.

    ``days`` são dias desde 1970-01-01 (o ``date`` do cubo). Eixo de datas, ``n_tokens`` ou ``dim``
    diferentes num armazém existente levantam ``ValueError``.
    """
    path = Path(path)
    days = np.asarray(days, dtype=np.int32)
    T, N, D = len(days), int(n_tokens), int(dim)
    g = _open_complete(path, days) if path.exists() else None
    if g is not None:
        if not np.array_equal(g["date"][:], days):
            raise ValueError(f"token store {path} exists with a different date axis")
        if g["tokens"].shape != (T, N, D):
            raise ValueError(f"token store {path} exists with shape {g['tokens'].shape}, expected {(T, N, D)}")
        return g
    g = zarr.open_group(str(path), mode="w")
    g.create_array("tokens", shape=(T, N, D), chunks=(1, N, D), dtype=np.float16, fill_value=0)
    g.create_array("token_valid", shape=(T, N), chunks=(1, N), dtype=np.bool_, fill_value=False)
    g.create_array("token_doy", shape=(T, N), chunks=(1, N), dtype=np.int16, fill_value=-1)
    g.create_array("date", shape=(T,), chunks=(max(T, 1),), dtype=np.int32, fill_value=0)
    g.create_array("done", shape=(T,), chunks=(max(T, 1),), dtype=np.bool_, fill_value=False)
    g["date"][:] = days
    return g


def write_token_date(store: zarr.Group, t: int, tokens: np.ndarray, valid: np.ndarray, doy: np.ndarray) -> None:
    """Grava a data ``t``; ``done[t]`` só vira True depois dos três arrays."""
    store["tokens"][t] = tokens
    store["token_valid"][t] = valid
    store["token_doy"][t] = doy
    store["done"][t] = True


def extract_recorte(cube: zarr.Group, store: zarr.Group, encoder: torch.nn.Module, t_indices: list[int],
                    batch_size: int, device: str, patch_px: int, min_valid_frac: float) -> int:
    """Extrai os tokens das datas ``t_indices`` que ainda não estão ``done`` no armazém; devolve quantas gravou.

    Lê o cubo (DN brutos, uint16) em lotes de ``batch_size`` e grava cada data com ``write_token_date``,
    então uma falha no meio deixa ``done`` só nas datas já gravadas. Em ``device="cuda"`` roda sob
    ``torch.autocast`` fp16. Data não ``done`` no cubo levanta ``RuntimeError``.
    """
    if not np.array_equal(cube["date"][:], store["date"][:]):
        raise ValueError("cube and token store have different date axes")
    cube_done = cube["done"][:]
    store_done = store["done"][:]
    bad = [t for t in t_indices if not cube_done[t]]
    if bad:
        raise RuntimeError(f"cube dates not done: {bad}")
    pending = [t for t in t_indices if not store_done[t]]
    written = 0
    for i in range(0, len(pending), batch_size):
        ts = pending[i:i + batch_size]
        x = torch.from_numpy(np.stack([cube["x"][t] for t in ts]).astype(np.float32)).to(device)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=device.startswith("cuda")):
            out = encoder(x)
        tok = out.float().cpu().numpy().astype(np.float16)
        valid = np.stack([cube["valid"][t] for t in ts])
        doy = np.stack([cube["doy"][t] for t in ts])
        tv = token_validity(valid, patch_px, min_valid_frac)
        td = token_doy(doy, valid, patch_px)
        for j, t in enumerate(ts):
            write_token_date(store, t, tok[j], tv[j], td[j])
            written += 1
    return written
