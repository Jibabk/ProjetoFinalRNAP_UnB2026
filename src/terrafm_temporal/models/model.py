"""Modelo completo (cabeça temporal + decodificador) e perda mascarada (§4.4 do PLANO)."""
from __future__ import annotations

import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F

from terrafm_temporal.data.annual import N_FEAT
from terrafm_temporal.models.baselines import MeanTemporalHead
from terrafm_temporal.models.decoder import Decoder
from terrafm_temporal.models.ltae import LTAETemporalHead
from terrafm_temporal.models.temporal_mamba import MambaTemporalHead


DATE_MODES = ("real", "nominal", "none")
MASK_MODES = ("drop", "keep")


def nominal_doy(date: Tensor) -> Tensor:
    """Dia do ano (1..366) de ``date`` [...], em dias desde 1970-01-01."""
    d = np.asarray(date.detach().cpu().numpy(), dtype="datetime64[D]")
    doy = (d - d.astype("datetime64[Y]").astype("datetime64[D]")).astype(np.int64) + 1
    return torch.from_numpy(doy).to(date.device)


class TemporalForestModel(nn.Module):
    """Tokens por data -> embedding anual por token -> logits de floresta a 10 m por ano.

    ``date_mode`` (A1): ``real`` usa ``token_doy``; ``nominal`` usa o dia do ano de ``date``
    em todos os tokens; ``none`` não codifica a data (a cabeça pula a codificação).
    ``mask_mode`` (A3): ``drop`` usa ``token_valid``; ``keep`` mantém todos os passos e dá ao
    token sem dia real (``token_doy`` = -1) o dia nominal.
    """

    def __init__(
        self, head: nn.Module, decoder: Decoder, date_mode: str = "real", mask_mode: str = "drop"
    ) -> None:
        super().__init__()
        self.head = head
        self.decoder = decoder
        self.date_mode = date_mode
        self.mask_mode = mask_mode

    def forward(self, batch: dict) -> Tensor:
        """Usa tokens, token_valid, token_doy, year_idx e annual; devolve [B,Y,S,S].

        Tokens e atributos chegam em float16 e são convertidos para float32 aqui.
        """
        annual = batch["annual"]
        dev = next(self.parameters()).device
        tokens = batch["tokens"].to(dev, torch.float32)
        valid = batch["token_valid"].to(dev)
        doy = batch["token_doy"].to(dev)
        if self.date_mode == "nominal" or self.mask_mode == "keep":
            nom = nominal_doy(batch["date"].to(dev))[:, :, None].expand_as(doy).to(doy.dtype)
            doy = nom if self.date_mode == "nominal" else torch.where(doy == -1, nom, doy)
        if self.mask_mode == "keep":
            valid = torch.ones_like(valid)
        year_idx = batch["year_idx"].to(dev)
        feat = annual.to(dev, torch.float32)
        maps = self.head(tokens, valid, doy, year_idx, annual.shape[1])
        return self.decoder(maps, feat)


def build_model(model_cfg: dict) -> TemporalForestModel:
    """Monta o modelo a partir de `configs/model/*.yaml` (head em {mamba, mean, ltae}).

    `date_mode` (real|nominal|none) e `mask_mode` (drop|keep) são opcionais e valem só para mamba.
    """
    d = model_cfg["d"]
    kind = model_cfg["head"]
    date_mode = model_cfg.get("date_mode", "real")
    mask_mode = model_cfg.get("mask_mode", "drop")
    if date_mode not in DATE_MODES:
        raise ValueError(f"unknown date_mode {date_mode!r}; expected one of {DATE_MODES}")
    if mask_mode not in MASK_MODES:
        raise ValueError(f"unknown mask_mode {mask_mode!r}; expected one of {MASK_MODES}")
    if kind != "mamba" and (date_mode, mask_mode) != ("real", "drop"):
        raise ValueError(f"date_mode/mask_mode only apply to head: mamba (head={kind!r})")
    if kind == "mamba":
        head = MambaTemporalHead(
            d=d,
            d_state=model_cfg["d_state"],
            n_heads=model_cfg["n_heads"],
            kernel=model_cfg["kernel"],
            date_encoding=date_mode != "none",
        )
    elif kind == "mean":
        head = MeanTemporalHead(d=d)
    elif kind == "ltae":
        head = LTAETemporalHead(
            d=d,
            n_head=model_cfg["n_head"],
            d_k=model_cfg["d_k"],
            dropout=model_cfg["dropout"],
        )
    else:
        raise ValueError(f"head desconhecida: {kind!r}")
    dec = model_cfg["decoder"]
    return TemporalForestModel(
        head,
        Decoder(d=d, n_feat=N_FEAT, hidden=dec["hidden"], n_layers=dec["n_layers"]),
        date_mode=date_mode,
        mask_mode=mask_mode,
    )


def masked_bce(logits: Tensor, target: Tensor, pos_weight: float) -> Tensor:
    """BCE com `pos_weight`, média sobre os pixels com `target != -1` (0 se não houver)."""
    mask = target != -1
    if not mask.any():
        return logits.sum() * 0.0
    return F.binary_cross_entropy_with_logits(
        logits[mask],
        target[mask].to(logits.dtype),
        pos_weight=torch.tensor(pos_weight, dtype=logits.dtype, device=logits.device),
    )
