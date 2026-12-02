"""Sondagem linear de sanidade sobre os tokens de uma data (PLANO §4.7).

Rótulo do patch: fração de floresta = pixels de classe 3 / pixels com classe != 0 (a classe 0 é
sem dado e fica fora do denominador). O token só entra se for válido e se o patch tiver pelo menos
``min_labeled_frac`` de pixels rotulados. A sondagem nunca lê recortes ``test``.
"""
from __future__ import annotations

import csv
import datetime as dt

import numpy as np
import zarr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from terrafm_temporal.utils import repo_path

PROBE_SPLITS = ("train", "val")
_EPOCH = dt.date(1970, 1, 1)
FOREST_CLASS = 3


def patch_forest_label(mb_class: np.ndarray, patch_px: int, threshold: float,
                       min_labeled_frac: float) -> tuple[np.ndarray, np.ndarray]:
    """``mb_class[S,S]`` -> ``(label bool[N], usable bool[N])``, ``N = (S/patch_px)²`` em ordem linha/coluna.

    ``label``: fração de floresta (classe 3 sobre pixels com classe != 0) > ``threshold``.
    ``usable``: fração de pixels com classe != 0 no patch >= ``min_labeled_frac`` (e > 0).
    """
    S = mb_class.shape[0]
    if mb_class.ndim != 2 or mb_class.shape[1] != S or S % patch_px != 0:
        raise ValueError(f"expected a square array with side multiple of {patch_px}, got {mb_class.shape}")
    n = S // patch_px
    blocks = mb_class.reshape(n, patch_px, n, patch_px)
    n_lab = (blocks != 0).sum(axis=(1, 3)).reshape(-1)
    n_for = (blocks == FOREST_CLASS).sum(axis=(1, 3)).reshape(-1)
    usable = (n_lab > 0) & (n_lab / patch_px**2 >= min_labeled_frac)
    frac = np.divide(n_for, n_lab, out=np.zeros(n_lab.shape, dtype=np.float64), where=n_lab > 0)
    return frac > threshold, usable


def collect_probe_data(data_cfg: dict, probe_cfg: dict, split: str) -> tuple[np.ndarray, np.ndarray]:
    """Tokens e rótulos da data da sondagem nos recortes de ``split`` (``train`` ou ``val``).

    Devolve ``X float32[M,768]`` e ``y bool[M]`` dos tokens válidos e utilizáveis. Só o índice da
    data da sondagem precisa estar ``done``. ``split`` fora de {train, val}, inclusive ``test``,
    levanta ``ValueError`` antes de abrir qualquer arquivo.
    """
    if split not in PROBE_SPLITS:
        raise ValueError(f"split must be one of {PROBE_SPLITS}, got {split!r}")
    paths = data_cfg["paths"]
    tokens_dir, labels_dir = repo_path(paths["tokens"]), repo_path(paths["labels"])
    patch_px = data_cfg["tokens"]["patch_px"]
    date = dt.date.fromisoformat(str(probe_cfg["date"]))
    day = (date - _EPOCH).days
    with open(repo_path(paths["splits"]), newline="", encoding="utf-8") as f:
        ids = sorted(r["recorte_id"] for r in csv.DictReader(f) if r["split"] == split)
    xs, ys = [], []
    for rid in ids:
        store = zarr.open_group(str(tokens_dir / f"{rid}.zarr"), mode="r")
        hit = np.flatnonzero(store["date"][:] == day)
        if len(hit) != 1:
            raise ValueError(f"date {date} is not in the date axis of {rid}")
        t = int(hit[0])
        if not store["done"][t]:
            raise RuntimeError(f"tokens of {rid} for {date} are not done")
        lab = zarr.open_group(str(labels_dir / f"{rid}.zarr"), mode="r")
        years = lab["year"][:]
        yi = np.flatnonzero(years == date.year)
        if len(yi) != 1:
            raise ValueError(f"label year {date.year} is not in the labels of {rid}")
        label, usable = patch_forest_label(lab["mb_class"][int(yi[0])], patch_px,
                                           probe_cfg["forest_threshold"], probe_cfg["min_labeled_frac"])
        keep = store["token_valid"][t] & usable
        xs.append(store["tokens"][t][keep].astype(np.float32))
        ys.append(label[keep])
    if not xs:
        raise RuntimeError(f"no recortes in split {split!r}")
    return np.concatenate(xs), np.concatenate(ys)


def run_probe(X_tr: np.ndarray, y_tr: np.ndarray, X_val: np.ndarray, y_val: np.ndarray,
              seed: int, max_iter: int) -> dict:
    """``StandardScaler`` + regressão logística balanceada, ajustados só no treino."""
    model = make_pipeline(StandardScaler(),
                          LogisticRegression(class_weight="balanced", max_iter=max_iter, random_state=seed))
    model.fit(X_tr, y_tr)
    return {
        "bal_acc_train": float(balanced_accuracy_score(y_tr, model.predict(X_tr))),
        "bal_acc_val": float(balanced_accuracy_score(y_val, model.predict(X_val))),
        "n_train": int(len(y_tr)),
        "n_val": int(len(y_val)),
        "pos_frac_train": float(np.mean(y_tr)),
        "pos_frac_val": float(np.mean(y_val)),
    }
