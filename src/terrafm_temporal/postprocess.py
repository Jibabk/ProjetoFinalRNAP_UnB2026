"""Pós-processamento: ano de início e idade da regeneração (PLANO §4.3)."""
from __future__ import annotations

import numpy as np


def onset_year(
    yhat: np.ndarray,
    years: list[int],
    first: int = 2018,
    last: int = 2024,
    k: int = 2,
) -> np.ndarray:
    """Ano de início a*: primeiro a em [first, last] com yhat[a-1]=0 e yhat[a..a+k-1]=1.

    `yhat` é bool[Y, ...] alinhado a `years`. Retorna int16[...]; 0 se não houver
    início. Anos a+k-1 além do último ano disponível não valem.
    """
    yhat = np.asarray(yhat).astype(bool)
    if yhat.shape[0] != len(years):
        raise ValueError("yhat.shape[0] deve ser igual a len(years)")
    out = np.zeros(yhat.shape[1:], dtype=np.int16)
    # percorre do último ao primeiro candidato: o início mais antigo sobrescreve
    for a in range(last, first - 1, -1):
        if a not in years:
            continue
        i = years.index(a)
        if i < 1 or i + k > len(years):
            continue
        ok = ~yhat[i - 1] & yhat[i : i + k].all(axis=0)
        out = np.where(ok, np.int16(a), out)
    return out


def regeneration_age(onset: np.ndarray, ref_year: int = 2025) -> np.ndarray:
    """Idade = ref_year - a* onde a* > 0; -1 nos demais pixels."""
    onset = np.asarray(onset)
    return np.where(onset > 0, ref_year - onset.astype(np.int32), -1).astype(np.int16)


def stable_forest(yhat: np.ndarray) -> np.ndarray:
    """Floresta em todos os anos (regeneração anterior a 2017 aparece aqui, sem idade)."""
    return np.asarray(yhat).astype(bool).all(axis=0)
