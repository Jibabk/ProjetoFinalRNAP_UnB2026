"""Baselines das cabeças temporais (§4.4 do PLANO).

B3: média anual dos tokens válidos (768) de cada ano -> `Linear(768, d)` -> mesmo decodificador
de P. Ano sem token válido recebe o embedding aprendido `empty_year`.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import zarr
from torch import Tensor, nn


class MeanTemporalHead(nn.Module):
    """B3: média dos tokens válidos por ano, projetada para d."""

    def __init__(self, d_in: int = 768, d: int = 128, max_years: int = 9) -> None:
        super().__init__()
        self.max_years = max_years
        self.proj = nn.Linear(d_in, d)
        self.empty_year = nn.Parameter(torch.zeros(d))

    def forward(
        self, tokens: Tensor, valid: Tensor, doy: Tensor, year_idx: Tensor, n_years: int
    ) -> Tensor:
        """tokens [B,T,N,d_in], valid [B,T,N], year_idx [B,T] -> [B,n_years,N,d].

        `doy` não é usado; fica na assinatura para B3 e P serem intercambiáveis.
        """
        dtype = self.proj.weight.dtype
        x = tokens.to(dtype)
        x = torch.where(valid[..., None], x, torch.zeros_like(x))
        years = torch.arange(n_years, device=tokens.device)
        in_year = (year_idx[..., None] == years).to(dtype)  # [B,T,Y]
        wgt = in_year[:, :, :, None] * valid[:, :, None, :].to(dtype)  # [B,T,Y,N]
        total = torch.einsum("btyn,btnc->bync", wgt, x)
        count = wgt.sum(dim=1)[..., None]  # [B,Y,N,1]
        out = self.proj(total / count.clamp_min(1))
        return torch.where(count == 0, self.empty_year.expand_as(out), out)


class TempCNN(nn.Module):
    """B2: TempCNN de Pelletier et al. (2019), reimplementada a partir da descrição do artigo.

    3 x (Conv1d(hidden, kernel, padding=kernel//2) + BatchNorm1d + ReLU + Dropout) -> Flatten
    -> Linear(hidden*n_steps, fc) + BatchNorm1d + ReLU + Dropout -> Linear(fc, 1).
    """

    def __init__(self, n_ch: int = 14, n_steps: int = 23, hidden: int = 64, kernel: int = 5,
                 fc: int = 256, dropout: float = 0.5) -> None:
        super().__init__()
        blocks, c_in = [], n_ch
        for _ in range(3):
            blocks += [nn.Conv1d(c_in, hidden, kernel, padding=kernel // 2), nn.BatchNorm1d(hidden),
                       nn.ReLU(), nn.Dropout(dropout)]
            c_in = hidden
        self.conv = nn.Sequential(*blocks)
        self.fc = nn.Sequential(nn.Flatten(), nn.Linear(hidden * n_steps, fc), nn.BatchNorm1d(fc),
                                nn.ReLU(), nn.Dropout(dropout), nn.Linear(fc, 1))

    def forward(self, x: Tensor) -> Tensor:
        """x [M,n_steps,n_ch] -> logits [M]."""
        return self.fc(self.conv(x.transpose(1, 2))).squeeze(-1)


# ------------------------------------------------------------------------------------------ B1
# B1: limiar clássico sobre NDVI ou NBR anual (canais 12 e 13 de data/annual), sem treino de rede.
INDEX_CHANNEL = {"ndvi": 12, "nbr": 13}


def fit_threshold(values: np.ndarray, target: np.ndarray, grid: np.ndarray) -> tuple[float, float]:
    """Limiar ``t`` da ``grid`` que maximiza a ``bal_acc`` de ``values >= t`` contra ``target`` (≠ -1).

    Usa um histograma por classe sobre a grade; em empate vale o menor limiar. Devolve ``(t, bal_acc)``.
    """
    v = np.asarray(values).ravel()
    y = np.asarray(target).ravel()
    keep = y != -1
    v, y = v[keep].astype(np.float32), y[keep]
    grid = np.asarray(grid, dtype=np.float64)
    n1, n0 = int((y == 1).sum()), int((y == 0).sum())
    if n1 == 0 or n0 == 0:
        raise ValueError(f"balanced accuracy undefined: {n0} negative and {n1} positive pairs")

    def ge_counts(sel: np.ndarray) -> np.ndarray:
        """Quantos valores de ``sel`` são ≥ cada ``grid[j]``."""
        bins = np.bincount(np.searchsorted(grid, v[sel], side="right"), minlength=len(grid) + 1)
        return bins[::-1].cumsum()[::-1][1:]  # valores com searchsorted > j  <=>  v >= grid[j]

    tpr = ge_counts(y == 1) / n1
    tnr = 1.0 - ge_counts(y == 0) / n0
    bal = (tpr + tnr) / 2
    j = int(np.argmax(bal))  # primeiro máximo = menor limiar
    return float(grid[j]), float(bal[j])


def _annual_pairs(ds, channel: int) -> tuple[np.ndarray, np.ndarray, int]:
    """Valores do índice e rótulos de todos os pares (pixel, ano) de ``ds``, sem abrir tokens de patch.

    Devolve ``(values float16, target int8, n_nodata)``; ``n_nodata`` conta os pares rotulados (≠ -1)
    cujos 14 canais anuais são 0 (pixel sem data válida no ano).
    """
    vals, tgts, n_nodata = [], [], 0
    for rid in ds.ids:
        date = zarr.open_group(str(ds.tokens_dir / f"{rid}.zarr"), mode="r")["date"][:]
        forest, years, _ = ds._forest_years(rid, date)
        a = zarr.open_group(str(ds.annual_dir / f"{rid}.zarr"), mode="r")
        ay = list(a["year"][:])
        feat = a["feat"][:][[ay.index(y) for y in years]]  # [Y,14,S,S], só os anos com rótulo
        labeled = forest != -1
        n_nodata += int((labeled & ~feat.any(axis=1)).sum())
        vals.append(feat[:, channel].ravel())
        tgts.append(forest.ravel())
    return np.concatenate(vals), np.concatenate(tgts), n_nodata


def train_threshold(model_cfg: dict, data_cfg: dict, train_cfg: dict, aoi: str) -> Path:
    """Ajusta B1: limiar de cada índice no ``train``, índice escolhido pela ``bal_acc`` na ``val``.

    No mini, ``val`` é o próprio ``train`` (``smoke: true``). Nunca abre recortes ``test``. Grava
    ``params.json`` e ``metrics.json`` (com ``n_nodata_pairs``: pares rotulados sem data válida).
    """
    from terrafm_temporal.data.dataset import TokenDataset
    from terrafm_temporal.evaluate import pixel_metrics
    from terrafm_temporal.utils import make_run_dir, repo_path

    seed = int(train_cfg["seed"])
    smoke = aoi == "mini"
    train_ds = TokenDataset(data_cfg, "train", aoi=aoi, annual=True)
    val_ds = TokenDataset(data_cfg, "train" if smoke else "val", aoi=aoi, annual=True)
    if len(train_ds) == 0 or len(val_ds) == 0:
        raise RuntimeError(f"empty dataset for aoi={aoi!r}: n_train={len(train_ds)} n_val={len(val_ds)}")
    g = model_cfg["grid"]
    grid = np.arange(float(g["start"]), float(g["stop"]) + float(g["step"]) / 2, float(g["step"]))

    by_index, n_nodata = {}, {}
    for name in model_cfg["indices"]:
        ch = INDEX_CHANNEL[name]
        xt, yt, n_nodata["train"] = _annual_pairs(train_ds, ch)
        xv, yv, n_nodata["val"] = _annual_pairs(val_ds, ch)
        t, train_acc = fit_threshold(xt, yt, grid)
        m = pixel_metrics((xv.astype(np.float32) >= t).astype(np.int8), yv)
        by_index[name] = {"threshold": t, "train_bal_acc": train_acc, "val_bal_acc": m["bal_acc"],
                          "val_f1_forest": m["f1_forest"]}
    best = max(by_index, key=lambda k: by_index[k]["val_bal_acc"])  # empate: o primeiro de ``indices``
    b = by_index[best]

    config = {"model": model_cfg, "train": dict(train_cfg), "aoi": aoi}
    run = make_run_dir(repo_path(data_cfg["paths"]["runs"]), model_cfg["name"], config, seed)
    params = {"index": best, "channel": INDEX_CHANNEL[best], "threshold": b["threshold"]}
    (run / "params.json").write_text(json.dumps(params, indent=2), encoding="utf-8")
    metrics = {"index": best, "threshold": b["threshold"], "train_bal_acc": b["train_bal_acc"],
               "val_bal_acc": b["val_bal_acc"], "val_f1_forest": b["val_f1_forest"], "by_index": by_index,
               "n_nodata_pairs": n_nodata, "smoke": smoke}
    (run / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return run
