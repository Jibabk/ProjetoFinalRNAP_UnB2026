"""Dataset de tokens pré-calculados para o treino da cabeça temporal (PLANO §4.1).

Cada item é um recorte inteiro: tokens, validade, dia do ano por token, datas e o alvo binário de floresta.
Os Zarr são abertos em ``__getitem__``, então o dataset funciona com ``num_workers > 0``.
"""
from __future__ import annotations

import csv

import torch
import zarr
from torch.utils.data import Dataset

from terrafm_temporal.data.mapbiomas import forest_target
from terrafm_temporal.utils import repo_path

SPLITS = ("train", "val", "test")


class TokenDataset(Dataset):
    """Um item por recorte do ``split``, em ordem de ``recorte_id``."""

    def __init__(self, data_cfg: dict, split: str):
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
        paths = data_cfg["paths"]
        self.tokens_dir = repo_path(paths["tokens"])
        self.labels_dir = repo_path(paths["labels"])
        with open(repo_path(paths["splits"]), newline="", encoding="utf-8") as f:
            self.ids = sorted(r["recorte_id"] for r in csv.DictReader(f) if r["split"] == split)
        for rid in self.ids:
            path = self.tokens_dir / f"{rid}.zarr"
            try:
                done = zarr.open_group(str(path), mode="r")["done"][:]
            except (zarr.errors.GroupNotFoundError, KeyError, FileNotFoundError) as e:
                raise RuntimeError(f"token store missing or unreadable for {rid}: {path}") from e
            if not done.all():
                raise RuntimeError(f"token store incomplete for {rid}: {int((~done).sum())} dates not done")

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, i: int) -> dict:
        rid = self.ids[i]
        s = zarr.open_group(str(self.tokens_dir / f"{rid}.zarr"), mode="r")
        lab = zarr.open_group(str(self.labels_dir / f"{rid}.zarr"), mode="r")
        return {
            "recorte_id": rid,
            "tokens": torch.from_numpy(s["tokens"][:]),
            "token_valid": torch.from_numpy(s["token_valid"][:]),
            "token_doy": torch.from_numpy(s["token_doy"][:]),
            "date": torch.from_numpy(s["date"][:]),
            "forest": torch.from_numpy(forest_target(lab["mb_class"][:])),
            "years": torch.from_numpy(lab["year"][:]),
        }
