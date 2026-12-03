"""Laço de treino de P, B3 e B2 (``train_pixel``) com seleção de época pela validação (PLANO §4.4 e §4.5).

O ``test`` nunca é aberto: a escolha da época usa só a acurácia balanceada por pixel em ``val``.
"""
from __future__ import annotations

import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from terrafm_temporal.data.dataset import TokenDataset
from terrafm_temporal.evaluate import pixel_metrics
from terrafm_temporal.models.baselines import TempCNN
from terrafm_temporal.models.model import build_model, masked_bce
from terrafm_temporal.utils import make_run_dir, repo_path

LOG_COLUMNS = ["epoch", "train_loss", "val_loss", "val_bal_acc", "val_f1_forest", "s"]


def compute_pos_weight(ds: TokenDataset) -> float:
    """nº de pixels 0 / nº de pixels 1 em ``forest``, sem os -1. Lê só os rótulos, nunca os tokens."""
    n0 = n1 = 0
    for i in range(len(ds)):
        f = ds.forest_of(i)
        n0 += int((f == 0).sum())
        n1 += int((f == 1).sum())
    if n1 == 0 or n0 == 0:
        raise ValueError(f"pos_weight undefined: {n0} negative and {n1} positive pixels")
    return n0 / n1


def _to_device(batch: dict, device: torch.device) -> dict:
    """Tensores vão à GPU ainda em float16; o modelo converte para float32 lá."""
    return {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}


def _pick_device(name: str) -> torch.device:
    return torch.device("cpu" if name == "cuda" and not torch.cuda.is_available() else name)


@torch.no_grad()
def evaluate_split(model, loader, device, pos_weight: float = 1.0) -> dict:
    """Acurácia balanceada, F1 da floresta e perda média em ``loader`` (predição = logit > 0)."""
    model.eval()
    preds, targets, losses = [], [], []
    for batch in loader:
        batch = _to_device(batch, device)
        logits = model(batch)
        if not torch.isfinite(logits).all():
            raise RuntimeError(f"non-finite logits in validation ({batch['recorte_id'][0]})")
        target = batch["forest"]
        losses.append(float(masked_bce(logits, target, pos_weight)))
        preds.append((logits > 0).to(torch.int8).cpu())
        targets.append(target.cpu())
    m = pixel_metrics(torch.cat(preds), torch.cat(targets))
    return {"bal_acc": m["bal_acc"], "f1_forest": m["f1_forest"], "loss": float(np.mean(losses))}


def train(model_cfg: dict, data_cfg: dict, train_cfg: dict, aoi: str, epochs: int | None = None,
          on_epoch=None) -> Path:
    """Treina, guarda o melhor ``model.pth`` pela ``bal_acc`` de val e devolve a pasta da rodada.

    No mini, ``val`` é o próprio ``train`` (teste de fumaça; ``smoke: true`` no ``metrics.json``).
    ``on_epoch(dict)`` é chamado ao fim de cada época com as colunas do ``train_log.csv``.
    """
    seed = int(train_cfg["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    n_epochs = int(epochs if epochs is not None else train_cfg["epochs"])
    patience = int(train_cfg["patience"])
    device = _pick_device(train_cfg.get("device", "cuda"))

    smoke = aoi == "mini"
    train_ds = TokenDataset(data_cfg, "train", aoi=aoi, annual=True)
    val_ds = TokenDataset(data_cfg, "train" if smoke else "val", aoi=aoi, annual=True)
    if len(train_ds) == 0 or len(val_ds) == 0:
        raise RuntimeError(f"empty dataset for aoi={aoi!r}: n_train={len(train_ds)} n_val={len(val_ds)}")
    pos_weight = compute_pos_weight(train_ds)

    gen = torch.Generator().manual_seed(seed)
    nw = int(train_cfg["num_workers"])
    train_loader = DataLoader(train_ds, batch_size=int(train_cfg["batch_size"]), shuffle=True, generator=gen,
                              num_workers=nw)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=nw)

    model = build_model(model_cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(train_cfg["lr"]),
                            weight_decay=float(train_cfg["weight_decay"]))

    config = {"model": model_cfg, "train": {**train_cfg, "epochs": n_epochs}, "aoi": aoi}
    run = make_run_dir(repo_path(data_cfg["paths"]["runs"]), model_cfg["name"], config, seed)
    log_path = run / "train_log.csv"
    with open(log_path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(LOG_COLUMNS)

    best, best_epoch, best_metrics, since_best, times = -1.0, 0, {}, 0, []
    for epoch in range(1, n_epochs + 1):
        t0 = time.monotonic()
        model.train()
        losses = []
        for batch in train_loader:
            batch = _to_device(batch, device)
            loss = masked_bce(model(batch), batch["forest"], pos_weight)
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at epoch {epoch}")
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        val = evaluate_split(model, val_loader, device, pos_weight)
        secs = time.monotonic() - t0
        times.append(secs)
        row = {"epoch": epoch, "train_loss": float(np.mean(losses)), "val_loss": val["loss"],
               "val_bal_acc": val["bal_acc"], "val_f1_forest": val["f1_forest"], "s": secs}
        with open(log_path, "a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=LOG_COLUMNS).writerow(row)
        if on_epoch is not None:
            on_epoch(row)
        if val["bal_acc"] > best:
            best, best_epoch, since_best = val["bal_acc"], epoch, 0
            best_metrics = {"val_bal_acc": val["bal_acc"], "val_f1_forest": val["f1_forest"],
                            "val_loss": val["loss"]}
            torch.save(model.state_dict(), run / "model.pth")
        else:
            since_best += 1
            if since_best >= patience:
                break

    metrics = {"best_epoch": best_epoch, **best_metrics, "pos_weight": pos_weight, "n_train": len(train_ds),
               "n_val": len(val_ds), "epochs_run": len(times), "epoch_s_mean": float(np.mean(times)),
               "smoke": smoke}
    (run / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return run


def _load_pixel_pairs(data_cfg: dict, split: str, aoi: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Lê ``<split>.npz`` e achata os pares (pixel, ano) com rótulo ≠ -1: ``x [M,23,14]``, ``y [M]``."""
    key = "pixel_samples_mini" if aoi == "mini" else "pixel_samples"
    with np.load(repo_path(data_cfg["paths"][key]) / f"{split}.npz") as z:
        x, y = z["x"], z["y"]
    keep = y != -1
    return torch.from_numpy(x[keep].astype(np.float32)), torch.from_numpy(y[keep].astype(np.float32))


@torch.no_grad()
def _eval_pairs(model, x, y, device, chunk: int, pos_weight: torch.Tensor) -> dict:
    """Métricas e perda sobre os pares de ``x``/``y``, em blocos de ``chunk`` (predição = logit > 0)."""
    model.eval()
    logits = torch.cat([model(x[i:i + chunk].to(device)).cpu() for i in range(0, len(x), chunk)])
    if not torch.isfinite(logits).all():
        raise RuntimeError("non-finite logits in validation")
    loss = float(F.binary_cross_entropy_with_logits(logits, y, pos_weight=pos_weight.cpu()))
    m = pixel_metrics((logits > 0).to(torch.int8), y.to(torch.int8))
    return {"bal_acc": m["bal_acc"], "f1_forest": m["f1_forest"], "loss": loss}


def train_pixel(model_cfg: dict, data_cfg: dict, train_cfg: dict, aoi: str, epochs: int | None = None,
                on_epoch=None) -> Path:
    """Treina a TempCNN (B2) sobre pares (pixel, ano) rotulados e devolve a pasta da rodada.

    Mesma estrutura de rodada de ``train()``. A época é escolhida pela ``bal_acc`` na amostra de ``val``.
    ``metrics.json`` traz ``n_train_pairs`` e ``n_val_pairs`` no lugar de ``n_train`` e ``n_val``.
    """
    seed = int(train_cfg["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    n_epochs = int(epochs if epochs is not None else train_cfg["epochs"])
    patience = int(train_cfg["patience"])
    device = _pick_device(train_cfg.get("device", "cuda"))
    smoke = aoi == "mini"

    xt, yt = _load_pixel_pairs(data_cfg, "train", aoi)
    xv, yv = _load_pixel_pairs(data_cfg, "val", aoi)
    if len(xt) == 0 or len(xv) == 0:
        raise RuntimeError(f"empty pixel samples for aoi={aoi!r}: n_train={len(xt)} n_val={len(xv)}")
    n1 = float(yt.sum())
    n0 = len(yt) - n1
    if n1 == 0 or n0 == 0:
        raise ValueError(f"pos_weight undefined: {int(n0)} negative and {int(n1)} positive pairs")
    pos_weight = n0 / n1
    pw = torch.tensor(pos_weight, dtype=torch.float32)

    model = TempCNN(hidden=int(model_cfg["hidden"]), kernel=int(model_cfg["kernel"]),
                    fc=int(model_cfg["fc"]), dropout=float(model_cfg["dropout"])).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(train_cfg["lr"]),
                            weight_decay=float(train_cfg["weight_decay"]))
    bs, chunk = int(model_cfg["batch_pairs"]), int(model_cfg["predict_chunk"])
    gen = torch.Generator().manual_seed(seed)

    config = {"model": model_cfg, "train": {**train_cfg, "epochs": n_epochs}, "aoi": aoi}
    run = make_run_dir(repo_path(data_cfg["paths"]["runs"]), model_cfg["name"], config, seed)
    log_path = run / "train_log.csv"
    with open(log_path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(LOG_COLUMNS)

    best, best_epoch, best_metrics, since_best, times = -1.0, 0, {}, 0, []
    for epoch in range(1, n_epochs + 1):
        t0 = time.monotonic()
        model.train()
        losses = []
        perm = torch.randperm(len(xt), generator=gen)
        for i in range(0, len(perm), bs):
            idx = perm[i:i + bs]
            if len(idx) < 2:  # BatchNorm1d não treina com 1 exemplo
                continue
            logits = model(xt[idx].to(device))
            loss = F.binary_cross_entropy_with_logits(logits, yt[idx].to(device), pos_weight=pw.to(device))
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at epoch {epoch}")
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        val = _eval_pairs(model, xv, yv, device, chunk, pw)
        secs = time.monotonic() - t0
        times.append(secs)
        row = {"epoch": epoch, "train_loss": float(np.mean(losses)), "val_loss": val["loss"],
               "val_bal_acc": val["bal_acc"], "val_f1_forest": val["f1_forest"], "s": secs}
        with open(log_path, "a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=LOG_COLUMNS).writerow(row)
        if on_epoch is not None:
            on_epoch(row)
        if val["bal_acc"] > best:
            best, best_epoch, since_best = val["bal_acc"], epoch, 0
            best_metrics = {"val_bal_acc": val["bal_acc"], "val_f1_forest": val["f1_forest"],
                            "val_loss": val["loss"]}
            torch.save(model.state_dict(), run / "model.pth")
        else:
            since_best += 1
            if since_best >= patience:
                break

    metrics = {"best_epoch": best_epoch, **best_metrics, "pos_weight": pos_weight,
               "n_train_pairs": len(xt), "n_val_pairs": len(xv), "epochs_run": len(times),
               "epoch_s_mean": float(np.mean(times)), "smoke": smoke}
    (run / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return run
