"""Métricas por pixel da F3 (PLANO §4.6)."""
from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score, f1_score


def pixel_metrics(pred, target) -> dict:
    """F1 da classe floresta e acurácia balanceada, sem os pixels de rótulo -1.

    ``pred`` e ``target`` têm a mesma forma (tensores ou arrays); ``pred`` vale 0/1.
    Devolve ``{"f1_forest", "bal_acc", "n"}``; sem pixels rotulados, métricas 0.0 e ``n`` 0.
    """
    p = pred.detach().cpu().numpy() if isinstance(pred, torch.Tensor) else np.asarray(pred)
    t = target.detach().cpu().numpy() if isinstance(target, torch.Tensor) else np.asarray(target)
    keep = t != -1
    p, t = p[keep].astype(np.int8), t[keep].astype(np.int8)
    if t.size == 0:
        return {"f1_forest": 0.0, "bal_acc": 0.0, "n": 0}
    return {
        "f1_forest": float(f1_score(t, p, pos_label=1, zero_division=0)),
        "bal_acc": float(balanced_accuracy_score(t, p)),
        "n": int(t.size),
    }
