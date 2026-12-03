"""Modelo completo (cabeça temporal + decodificador) e perda mascarada (§4.4 do PLANO)."""
from __future__ import annotations

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from terrafm_temporal.data.annual import N_FEAT
from terrafm_temporal.models.baselines import MeanTemporalHead
from terrafm_temporal.models.decoder import Decoder
from terrafm_temporal.models.ltae import LTAETemporalHead
from terrafm_temporal.models.temporal_mamba import MambaTemporalHead


class TemporalForestModel(nn.Module):
    """Tokens por data -> embedding anual por token -> logits de floresta a 10 m por ano."""

    def __init__(self, head: nn.Module, decoder: Decoder) -> None:
        super().__init__()
        self.head = head
        self.decoder = decoder

    def forward(self, batch: dict) -> Tensor:
        """Usa tokens, token_valid, token_doy, year_idx e annual; devolve [B,Y,S,S].

        Tokens e atributos chegam em float16 e são convertidos para float32 aqui.
        """
        annual = batch["annual"]
        dev = next(self.parameters()).device
        tokens = batch["tokens"].to(dev, torch.float32)
        valid = batch["token_valid"].to(dev)
        doy = batch["token_doy"].to(dev)
        year_idx = batch["year_idx"].to(dev)
        feat = annual.to(dev, torch.float32)
        maps = self.head(tokens, valid, doy, year_idx, annual.shape[1])
        return self.decoder(maps, feat)


def build_model(model_cfg: dict) -> TemporalForestModel:
    """Monta o modelo a partir de `configs/model/*.yaml` (head em {mamba, mean, ltae})."""
    d = model_cfg["d"]
    kind = model_cfg["head"]
    if kind == "mamba":
        head = MambaTemporalHead(
            d=d,
            d_state=model_cfg["d_state"],
            n_heads=model_cfg["n_heads"],
            kernel=model_cfg["kernel"],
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
        head, Decoder(d=d, n_feat=N_FEAT, hidden=dec["hidden"], n_layers=dec["n_layers"])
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
