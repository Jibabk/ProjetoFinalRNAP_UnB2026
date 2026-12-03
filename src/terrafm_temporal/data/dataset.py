"""Dataset de tokens pré-calculados para o treino da cabeça temporal (PLANO §4.1).

Cada item é um recorte inteiro: tokens, validade, dia do ano por token, datas e o alvo binário de floresta.
Os Zarr são abertos em ``__getitem__``, então o dataset funciona com ``num_workers > 0``.
"""
from __future__ import annotations

import csv

import numpy as np
import torch
import zarr
from torch.utils.data import Dataset

from terrafm_temporal.data.annual import years_of_days
from terrafm_temporal.data.mapbiomas import forest_target
from terrafm_temporal.utils import repo_path

SPLITS = ("train", "val", "test")


class TokenDataset(Dataset):
    """Um item por recorte do ``split``, em ordem de ``recorte_id``."""

    def __init__(self, data_cfg: dict, split: str, aoi: str = "extrema", annual: bool = False):
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
        if aoi not in ("mini", "extrema"):
            raise ValueError(f"aoi must be 'mini' or 'extrema', got {aoi!r}")
        suffix = "_mini" if aoi == "mini" else ""
        paths = data_cfg["paths"]
        self.tokens_dir = repo_path(paths["tokens" + suffix])
        self.labels_dir = repo_path(paths["labels"])
        self.annual_dir = repo_path(paths["annual" + suffix]) if annual else None
        with open(repo_path(paths["splits"]), newline="", encoding="utf-8") as f:
            self.ids = sorted(r["recorte_id"] for r in csv.DictReader(f) if r["split"] == split)
        if aoi == "mini":  # o mini tem só alguns recortes de recortes.csv
            self.ids = [rid for rid in self.ids if (self.tokens_dir / f"{rid}.zarr").exists()]
        for rid in self.ids:
            path = self.tokens_dir / f"{rid}.zarr"
            try:
                done = zarr.open_group(str(path), mode="r")["done"][:]
            except (zarr.errors.GroupNotFoundError, KeyError, FileNotFoundError) as e:
                raise RuntimeError(f"token store missing or unreadable for {rid}: {path}") from e
            if not done.all():
                raise RuntimeError(f"token store incomplete for {rid}: {int((~done).sum())} dates not done")
            if self.annual_dir is not None:
                apath = self.annual_dir / f"{rid}.zarr"
                try:
                    adone = zarr.open_group(str(apath), mode="r")["done"][:]
                except (zarr.errors.GroupNotFoundError, KeyError, FileNotFoundError) as e:
                    raise RuntimeError(f"annual store missing or unreadable for {rid}: {apath}") from e
                if not adone.all():
                    raise RuntimeError(f"annual store incomplete for {rid}: {int((~adone).sum())} years not done")

    def __len__(self) -> int:
        return len(self.ids)

    def _forest_years(self, rid: str, date: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Lógica única de rótulo: (forest int8[Y,S,S], years int16[Y], day_year) para as datas do recorte."""
        lab = zarr.open_group(str(self.labels_dir / f"{rid}.zarr"), mode="r")
        day_year = years_of_days(date)
        lab_years = lab["year"][:]
        keep = np.flatnonzero(np.isin(lab_years, np.unique(day_year)))  # no mini: só os anos com data
        return forest_target(lab["mb_class"][keep]), lab_years[keep], day_year

    def forest_of(self, i: int) -> torch.Tensor:
        """Só o alvo de floresta do item ``i`` (sem carregar tokens), nos mesmos anos de ``__getitem__``."""
        rid = self.ids[i]
        date = zarr.open_group(str(self.tokens_dir / f"{rid}.zarr"), mode="r")["date"][:]
        return torch.from_numpy(self._forest_years(rid, date)[0])

    def __getitem__(self, i: int) -> dict:
        rid = self.ids[i]
        s = zarr.open_group(str(self.tokens_dir / f"{rid}.zarr"), mode="r")
        date = s["date"][:]
        forest, years, day_year = self._forest_years(rid, date)
        item = {
            "recorte_id": rid,
            "tokens": torch.from_numpy(s["tokens"][:]),
            "token_valid": torch.from_numpy(s["token_valid"][:]),
            "token_doy": torch.from_numpy(s["token_doy"][:]),
            "date": torch.from_numpy(date),
            "forest": torch.from_numpy(forest),
            "years": torch.from_numpy(years),
            "year_idx": torch.from_numpy((day_year - years.min()).astype(np.int64)),
        }
        if self.annual_dir is not None:
            a = zarr.open_group(str(self.annual_dir / f"{rid}.zarr"), mode="r")
            item["annual"] = torch.from_numpy(a["feat"][:])
        return item
